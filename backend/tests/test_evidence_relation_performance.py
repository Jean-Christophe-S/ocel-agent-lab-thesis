"""Exact membership must not require an unindexed scan for every source row."""

import hashlib
import sqlite3

import pytest

from app.domain.models import ColumnInfo, SchemaContext, TableInfo
from app.evidence.models import (
    EvidenceAccessScope,
    EvidencePolicy,
    EvidenceQuestionType,
    EvidenceRequest,
    EvidenceResultShape,
    EvidenceStage,
)
from app.evidence.probes import DeterministicProbeCompiler
from app.evidence.signatures import evidence_request_signature
from app.evidence.sql_sandbox import EvidenceSecurityError, EvidenceSQLSandbox


def _compile(path, source_types, target_types):
    columns = [f"k{i}" for i in range(len(source_types))]
    schema = SchemaContext(
        tables=[
            TableInfo(
                name=name,
                columns=[
                    ColumnInfo(name=column, data_type=kind)
                    for column, kind in zip(columns, kinds, strict=True)
                ],
            )
            for name, kinds in (("u", source_types), ("v", target_types))
        ]
    )
    request = EvidenceRequest(
        request_id="exact-membership",
        need_id="overlap",
        run_id="run-1",
        stage=EvidenceStage.AGENT_1,
        dataset_id="opaque-source",
        dataset_hash="sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(),
        policy_version="1.0",
        probe_version="1.0",
        tier=2,
        probe_type=EvidenceQuestionType.SOURCE_OVERLAP,
        tables=["u", "v"],
        columns={"u": columns, "v": columns},
        expected_result_shape=EvidenceResultShape.RELATION_METRICS,
        access_scope=EvidenceAccessScope(run_id="run-1"),
    )
    policy = EvidencePolicy(enabled=True)
    query = DeterministicProbeCompiler().compile(request, schema, policy)
    return request, policy, query


def _database(path, source_types, target_types, source_rows, target_rows):
    with sqlite3.connect(path) as connection:
        for name, kinds, rows in (
            ("u", source_types, source_rows),
            ("v", target_types, target_rows),
        ):
            columns = ", ".join(f"k{i} {kind}" for i, kind in enumerate(kinds))
            connection.execute(f"CREATE TABLE {name} ({columns})")
            placeholders = ", ".join("?" for _ in kinds)
            connection.executemany(f"INSERT INTO {name} VALUES ({placeholders})", rows)


@pytest.mark.parametrize(
    "source_types,target_types,source_rows,target_rows",
    [
        (
            ["TEXT"],
            [""],
            [("1",), ("2",), (None,), ("absent",)],
            [(1,), ("1",), (1,), (2,), (None,)],
        ),
        (
            ["INTEGER"],
            ["TEXT"],
            [(1,), (2,), (None,)],
            [("01",), ("1",), ("2",), (None,)],
        ),
        (
            ["TEXT COLLATE NOCASE"],
            ["TEXT"],
            [("A",), ("b",), ("c",)],
            [("a",), ("A",), ("B",), (None,)],
        ),
        (
            ["TEXT", "INTEGER"],
            ["TEXT", "TEXT"],
            [("a", 1), ("a", 2), ("b", 1), (None, 1), ("b", None)],
            [("a", "01"), ("a", "1"), ("b", "1"), ("a", None)],
        ),
    ],
)
def test_membership_matches_exists_under_affinity_collation_duplicates_and_nulls(
    tmp_path, source_types, target_types, source_rows, target_rows
):
    path = tmp_path / "opaque.sqlite"
    _database(path, source_types, target_types, source_rows, target_rows)
    request, policy, query = _compile(path, source_types, target_types)
    before = path.read_bytes()
    predicates = " AND ".join(f"s.k{i} = t.k{i}" for i in range(len(source_types)))
    present = " AND ".join(f"s.k{i} IS NOT NULL" for i in range(len(source_types)))
    with sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True) as connection:
        expected = connection.execute(
            "SELECT COUNT(*), COUNT(CASE WHEN EXISTS "
            f"(SELECT 1 FROM v t WHERE {predicates}) THEN s.k0 END) "
            f"FROM u s WHERE {present}"
        ).fetchone()
    raw = EvidenceSQLSandbox([tmp_path]).execute(
        path,
        query,
        policy,
        request_id=request.request_id,
        request_signature=evidence_request_signature(request),
        evidence_id="exact-test",
        expected_dataset_hash=request.dataset_hash,
    )
    assert raw.rows == [
        {"source_non_null_rows": expected[0], "matched_source_rows": expected[1]}
    ]
    assert path.read_bytes() == before


def test_unindexed_disjoint_projection_finishes_with_bounded_sqlite_work(tmp_path):
    path = tmp_path / "opaque.sqlite"
    _database(
        path,
        ["TEXT"],
        ["TEXT"],
        [(f"left-{i}",) for i in range(5000)],
        [(f"right-{i}",) for i in range(5000)],
    )
    _, policy, query = _compile(path, ["TEXT"], ["TEXT"])
    normalized = EvidenceSQLSandbox([tmp_path]).validate(query, policy)
    steps = 0

    def limit_work():
        nonlocal steps
        steps += 1000
        return int(steps >= 1_000_000)

    with sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True) as connection:
        connection.set_progress_handler(limit_work, 1000)
        result = connection.execute(
            normalized.normalized_sql, normalized.parameters
        ).fetchone()
    assert result == (5000, 0)
    assert steps < 1_000_000


@pytest.mark.parametrize(
    "mutation",
    [
        lambda sql: sql.replace("COUNT(*)", 'MAX("s"."k0")'),
        lambda sql: sql.replace(
            'FROM "v" AS "t"', 'FROM "v" AS "t" WHERE "t"."k0" IS NOT NULL'
        ),
        lambda sql: sql.removesuffix("LIMIT 1"),
    ],
)
def test_full_internal_projection_cannot_authorize_an_arbitrary_unbounded_select(
    tmp_path, mutation
):
    path = tmp_path / "opaque.sqlite"
    _database(path, ["TEXT"], ["TEXT"], [("a",)], [("a",)])
    _, policy, query = _compile(path, ["TEXT"], ["TEXT"])
    altered = query.model_copy(update={"sql": mutation(query.sql)})
    with pytest.raises(EvidenceSecurityError, match="bounded LIMIT"):
        EvidenceSQLSandbox([tmp_path]).validate(altered, policy)


def test_membership_template_cannot_be_reused_by_an_unrelated_probe(tmp_path):
    path = tmp_path / "opaque.sqlite"
    _database(path, ["TEXT"], ["TEXT"], [("a",)], [("a",)])
    _, policy, query = _compile(path, ["TEXT"], ["TEXT"])
    query.probe_type = EvidenceQuestionType.REPRESENTATIVE_VALUES
    with pytest.raises(EvidenceSecurityError, match="bounded LIMIT"):
        EvidenceSQLSandbox([tmp_path]).validate(query, policy)
