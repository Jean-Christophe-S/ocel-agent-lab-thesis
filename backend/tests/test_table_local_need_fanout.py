"""Explicit local fanout retains scope, signatures and real probe budgets."""

import hashlib
import sqlite3

import pytest

from app.datasets.manager import DatasetManager
from app.domain.models import SchemaContext
from app.evidence import profiling as candidate
from app.evidence.budget import EvidenceBudgetExceeded, EvidenceBudgetTracker
from app.evidence.models import EvidenceNeed, EvidencePolicy
from app.evidence.probes import DeterministicProbeCompiler
from app.evidence.service import EvidenceProbeService
from app.evidence.sql_sandbox import EvidenceSQLSandbox
from app.evidence.store import EvidenceStore


def need(kind="value_diverse_sample"):
    tables = [f"local_{i:02d}" for i in range(12)]
    return EvidenceNeed(
        need_id="group",
        stage="agent_3",
        requesting_component="agent_3",
        question_type=kind,
        question="Inspect each explicit local tuple.",
        rationale="Source-only fixture.",
        decision_to_support="Keep all local obligations.",
        tables=tables,
        columns={table: ["id", "value"] for table in tables},
        decision_item_ids=["item-a", "item-b"],
        triggering_issue_ids=["issue"],
        blocking=True,
        expected_result_shape="rows",
    )


@pytest.mark.parametrize("kind", ["candidate_key", "value_diverse_sample"])
def test_all_tables_columns_metadata_and_ids_preserved(kind):
    grouped = need(kind)
    before = grouped.model_dump(mode="json")
    atoms = candidate.atomic_table_local_needs(grouped)
    assert len(atoms) == 12 and all(item.need_id == grouped.need_id for item in atoms)
    assert {item.tables[0] for item in atoms} == set(grouped.tables)
    for atom in atoms:
        data = atom.model_dump(mode="json")
        for key in before.keys() - {"need_id", "tables", "columns"}:
            assert data[key] == before[key]
        assert atom.columns == {atom.tables[0]: grouped.columns[atom.tables[0]]}
    reordered = grouped.model_copy(update={"tables": list(reversed(grouped.tables))})
    assert {atom.need_id for atom in candidate.atomic_table_local_needs(reordered)} == {
        atom.need_id for atom in atoms
    }
    assert grouped.model_dump(mode="json") == before


@pytest.mark.parametrize("kind", ["candidate_key", "value_diverse_sample"])
def test_real_sql_compiles_and_executes_every_local_table(kind):
    grouped = need(kind)
    policy = EvidencePolicy(enabled=True)
    schema = SchemaContext.model_validate(
        {
            "tables": [
                {
                    "name": table,
                    "columns": [
                        {"name": "id", "data_type": "INTEGER"},
                        {"name": "value", "data_type": "TEXT"},
                    ],
                }
                for table in grouped.tables
            ]
        }
    )
    plan = candidate.EvidenceProfiler().plan_tier2(
        need=grouped,
        run_id="fixture",
        dataset_id="fixture",
        dataset_hash="sha256:" + "0" * 64,
        policy=policy,
    )
    assert len(plan.requests) == 12
    assert plan.relevant_columns == grouped.columns
    assert len({r.request_id for r in plan.requests}) == 12
    assert all(r.need_id == grouped.need_id for r in plan.requests)
    with sqlite3.connect(":memory:") as db:
        for table in grouped.tables:
            db.execute(f'CREATE TABLE "{table}" (id INTEGER,value TEXT)')
            db.executemany(f'INSERT INTO "{table}" VALUES (?,?)', [(1, "a"), (2, "b")])
        for request in plan.requests:
            query = DeterministicProbeCompiler().compile(request, schema, policy)
            assert db.execute(query.sql, query.parameters).fetchall()
    assert policy == EvidencePolicy(enabled=True)


@pytest.mark.parametrize(
    "kind",
    [
        "relation_coverage",
        "source_overlap",
        "join_cardinality",
        "document_flow",
        "orphans",
    ],
)
def test_endpoint_and_join_work_never_split(kind):
    grouped = need().model_copy(update={"question_type": kind})
    assert candidate.atomic_table_local_needs(grouped) == [grouped]


def test_missing_explicit_columns_fails_closed():
    grouped = need()
    grouped.columns.pop(grouped.tables[-1])
    with pytest.raises(candidate.EvidenceProfilingError):
        candidate.atomic_table_local_needs(grouped)


def test_join_metadata_on_local_type_is_not_reinterpreted():
    grouped = need().model_copy(update={"join_path_candidate_ids": ["path-proof"]})
    with pytest.raises(candidate.EvidenceProfilingError):
        candidate.atomic_table_local_needs(grouped)


@pytest.mark.parametrize("kind", ["candidate_key", "value_diverse_sample"])
def test_real_service_charges_each_atom_and_keeps_remaining_tables_after_cap(
    tmp_path, kind
):
    grouped = need(kind)
    registry = tmp_path / "registry"
    external = tmp_path / "external"
    registration = registry / "local_fixture"
    registration.mkdir(parents=True)
    (registration / "dataset.yaml").write_text(
        "id: local_fixture\nname: Local fixture\ndescription: Offline test\n"
        "database: source.sqlite\nsource_type: sqlite\n"
        "relative_source_path: local_fixture/source.sqlite\n",
        "utf8",
    )
    source = external / "local_fixture/source.sqlite"
    source.parent.mkdir(parents=True)
    with sqlite3.connect(source) as db:
        for table in grouped.tables:
            db.execute(f'CREATE TABLE "{table}" (id INTEGER,value TEXT)')
            db.executemany(f'INSERT INTO "{table}" VALUES (?,?)', [(1, "a"), (2, "b")])
    digest = "sha256:" + hashlib.sha256(source.read_bytes()).hexdigest()
    policy = EvidencePolicy(enabled=True, max_queries_per_run=2)
    manager = DatasetManager(registry, external)
    plan = candidate.EvidenceProfiler().plan_tier2(
        need=grouped,
        run_id="fixture",
        dataset_id="local_fixture",
        dataset_hash=digest,
        policy=policy,
    )
    service = EvidenceProbeService(
        datasets=manager,
        sandbox=EvidenceSQLSandbox([external]),
        store=EvidenceStore(tmp_path / "cache"),
    )
    tracker = EvidenceBudgetTracker(policy)
    schema = manager.inspect_schema_tier0("local_fixture")
    before = grouped.model_dump(mode="json")
    for request in plan.requests[:2]:
        result = service.execute(
            request,
            schema=schema,
            policy=policy,
            budget=tracker,
            run_directory=tmp_path / "run",
        )
        assert result.summary.metrics
    with pytest.raises(EvidenceBudgetExceeded, match="queries"):
        service.execute(
            plan.requests[2],
            schema=schema,
            policy=policy,
            budget=tracker,
            run_directory=tmp_path / "run",
        )
    assert tracker.snapshot().consumed.queries == 2
    assert policy.max_queries_per_run == 2
    assert len(plan.requests) == 12 and grouped.model_dump(mode="json") == before
    # The real A3 scheduler removes seen signatures before its per-round cap.
    from types import SimpleNamespace

    from app.evidence.agent3_loop import _new_requests
    from app.evidence.signatures import evidence_request_signature

    checkpoint = SimpleNamespace(
        seen_request_signatures=[
            evidence_request_signature(r) for r in plan.requests[:2]
        ]
    )
    remaining = _new_requests(plan.requests, checkpoint)
    assert [r.tables[0] for r in remaining] == grouped.tables[2:]
    assert [r.tables[0] for r in remaining[:2]] == grouped.tables[2:4]


def test_duplicate_table_scope_is_not_multiplied():
    grouped = need()
    grouped.tables.append(grouped.tables[0])
    with pytest.raises(candidate.EvidenceProfilingError):
        candidate.atomic_table_local_needs(grouped)
