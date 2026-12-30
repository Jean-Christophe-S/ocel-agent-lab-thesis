"""Offline bounded integration tests; never import the inert app as production."""
import hashlib
import sqlite3
import sys
from types import SimpleNamespace

import pytest
from test_source_cohort import candidate, fixture

from app.datasets.manager import DatasetManager
from app.validation import materialized_data as materialized

PAIR = ('Snapshot observed', 'Entity')


class SourceManager(DatasetManager):
    def __init__(self, path):
        self.path = path

    def source_provenance(self, dataset_id):
        return SimpleNamespace(
            sha256='sha256:' + hashlib.sha256(self.path.read_bytes()).hexdigest()
        )

    def load_metadata(self, dataset_id):
        return dataset_id

    def resolve_source_path(self, metadata):
        return self.path

    def _connect_readonly(self, metadata):
        return self._open_sqlite_readonly(self.path)


def source(tmp_path, **kwargs):
    db, schema, bp, sql, results = fixture(**kwargs)
    db.commit()
    path = tmp_path / 'source.sqlite'
    with sqlite3.connect(path) as saved:
        db.backup(saved)
    db.close()
    manager = SourceManager(path)
    return manager, manager.source_provenance('source').sha256, schema, bp, sql, results


@pytest.mark.parametrize('empty', [False, True])
def test_integration_only_downgrades_proven_heuristic(tmp_path, monkeypatch, empty):
    manager, sha, schema, bp, sql, results = source(tmp_path, empty=empty)
    monkeypatch.setitem(sys.modules, 'app.validation.source_cohort', candidate)
    baseline = materialized.MaterializedDataValidator(
        enforce_semantic_expectations=True
    ).validate(schema, bp, sql, results)
    blocked = {i.code for i in baseline if i.blocking}
    target = 'expected_e2o_pair_zero_rows' if empty else 'mapping_excessive_fanout'
    assert target in blocked
    validator = materialized.MaterializedDataValidator(
        enforce_semantic_expectations=True,
        source_manager=manager,
        source_dataset_id='source',
        source_sha256=sha,
    )
    issues = validator.validate(schema, bp, sql, results)
    assert {i.code for i in issues if i.blocking} == blocked - {target}
    assert any(
        i.code
        == (
            'source_empty_optional_reference'
            if empty
            else 'mapping_source_cohort_fanout'
        )
        and not i.blocking
        for i in issues
    )
    assert manager.source_provenance('source').sha256 == sha
    assert validator.source_proof_audit['query_count'] > 3
    assert validator.source_proof_audit['elapsed_ms'] >= 0


@pytest.mark.parametrize(
    'defect',
    [
        'timeout',
        'sqlite_failure',
        'sha_before',
        'sha_after',
        'invalid_bag',
        'incomplete',
        'untrusted',
    ],
)
def test_failures_retain_all_blocking_findings(tmp_path, monkeypatch, defect):
    manager, sha, schema, bp, sql, results = source(tmp_path)
    if defect == 'sqlite_failure':
        def fail(_):
            raise sqlite3.OperationalError('offline failure')
        monkeypatch.setattr(manager, '_connect_readonly', fail)
    elif defect == 'sha_before':
        sha = 'sha256:' + '0' * 64
    elif defect == 'sha_after':
        real = candidate._ProofBudget.source_sha256
        calls = []
        def changed(budget, path):
            calls.append(path)
            return real(budget, path) if len(calls) == 1 else 'changed'
        monkeypatch.setattr(candidate._ProofBudget, 'source_sha256', changed)
    elif defect == 'invalid_bag':
        result = next(
            r for r in results if r.intermediate_table_name == 'event_object_relations'
        )
        result.materialized_rows.append(dict(result.materialized_rows[0]))
        result.row_count += 1
    elif defect == 'incomplete':
        results[0].diagnostics['materialization_complete'] = False
    elif defect == 'untrusted':
        manager = {'proof': True}
    proofs, audit = candidate.source_backed_cohorts(
        manager,
        'source',
        sha,
        schema,
        bp,
        sql,
        results,
        {PAIR},
        timeout_seconds=0 if defect == 'timeout' else 5,
    )
    assert proofs == {}
    assert audit['status'] != 'proved'


def test_no_eligible_pair_never_opens_or_hashes_source(tmp_path, monkeypatch):
    manager, sha, schema, bp, sql, results = source(tmp_path)
    def forbidden(_):
        pytest.fail('ineligible proof touched source')
    monkeypatch.setattr(manager, 'source_provenance', forbidden)
    monkeypatch.setattr(manager, 'resolve_source_path', forbidden)
    monkeypatch.setattr(manager, '_connect_readonly', forbidden)
    proofs, audit = candidate.source_backed_cohorts(
        manager, 'source', sha, schema, bp, sql, results, {('unrelated', 'pair')}
    )
    assert not proofs
    assert audit['query_count'] == 0
    assert audit['status'] == 'no_eligible_blocking_pairs'


def test_duplicate_gate_survives_source_context(tmp_path, monkeypatch):
    manager, sha, schema, bp, sql, results = source(tmp_path)
    monkeypatch.setitem(sys.modules, 'app.validation.source_cohort', candidate)
    result = next(
        r for r in results if r.intermediate_table_name == 'event_object_relations'
    )
    result.materialized_rows.append(dict(result.materialized_rows[0]))
    result.row_count += 1
    validator = materialized.MaterializedDataValidator(
        source_manager=manager, source_dataset_id='source', source_sha256=sha
    )
    issues = validator.validate(schema, bp, sql, results)
    baseline = materialized.MaterializedDataValidator().validate(
        schema, bp, sql, results
    )
    assert [(i.code, i.blocking, i.severity) for i in issues] == [
        (i.code, i.blocking, i.severity) for i in baseline
    ]
    assert any(i.blocking and i.code == 'mapping_excessive_fanout' for i in issues)


def test_sqlite_progress_handler_interrupts_expensive_query(tmp_path, monkeypatch):
    manager, sha, schema, bp, sql, results = source(tmp_path)
    def expensive(connection, *args, **kwargs):
        connection.execute(
            'WITH RECURSIVE n(x) AS (VALUES(0) UNION ALL '
            'SELECT x+1 FROM n WHERE x<100000000) SELECT sum(x) FROM n'
        ).fetchone()
        pytest.fail('deadline did not interrupt query')

    monkeypatch.setattr(candidate, 'measured_source_cohorts', expensive)
    proofs, audit = candidate.source_backed_cohorts(
        manager, 'source', sha, schema, bp, sql, results, {PAIR}, timeout_seconds=0.2
    )
    assert not proofs
    assert audit['error_type'] == 'OperationalError'
    assert 'interrupted' in audit['reason']
    assert manager.source_provenance('source').sha256 == sha


def test_existing_integer_recognizer_remains_without_source_queries(monkeypatch):
    from test_grounded_cohort_fanout import _execute, _fixture
    schema, bp = _fixture()
    sql, results = _execute(schema, bp)
    class ForbiddenManager(DatasetManager):
        def source_provenance(self, dataset_id):
            pytest.fail('integer recognizer unexpectedly read source')

    validator = materialized.MaterializedDataValidator(
        source_manager=ForbiddenManager(),
        source_dataset_id='source',
        source_sha256='sha256:' + '0' * 64,
    )
    issues = validator.validate(schema, bp, sql, results)
    assert any(
        i.code == 'mapping_grounded_cohort_fanout' and not i.blocking for i in issues
    )
    assert not any(i.code == 'mapping_excessive_fanout' for i in issues)
