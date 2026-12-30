"""Offline regressions for proof-only cooperative time and allocation limits."""
import sqlite3
import sys
from types import SimpleNamespace

import pytest
from test_source_cohort_integration import PAIR, candidate, materialized, source


def assert_blocker_retained(manager, sha, schema, bp, sql, results, monkeypatch):
    monkeypatch.setitem(sys.modules, 'app.validation.source_cohort', candidate)
    baseline = materialized.MaterializedDataValidator().validate(
        schema, bp, sql, results
    )
    validator = materialized.MaterializedDataValidator(
        source_manager=manager, source_dataset_id='source', source_sha256=sha)
    issues = validator.validate(schema, bp, sql, results)
    assert [(i.code, i.blocking, i.severity) for i in issues] == [
        (i.code, i.blocking, i.severity) for i in baseline]
    assert any(i.code == 'mapping_excessive_fanout' and i.blocking for i in issues)
    assert validator.source_proof_audit['status'] == 'unproven'
    return validator.source_proof_audit


def test_python_only_bag_checks_deadline_before_next_retention(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(candidate, 'monotonic', lambda: now[0])
    budget = candidate._ProofBudget()
    def rows():
        for i in range(20):
            now[0] += 1
            yield {'key': str(i)}
    with pytest.raises(candidate._BudgetExceeded, match='deadline'):
        candidate._bag(rows(), budget)
    assert budget.rows == 4


def test_python_loop_timeout_discards_proofs_and_preserves_gate(tmp_path, monkeypatch):
    manager, sha, schema, bp, sql, results = source(tmp_path)
    real = candidate._ProofBudget.each
    def expire_during_walk(budget, rows):
        for row in real(budget, rows):
            # This shape occurs only in the independent Python walk.
            if isinstance(row, tuple) and len(row) == 2 and isinstance(row[1], dict):
                budget.deadline = -1
                budget.check()
            yield row
    monkeypatch.setattr(candidate._ProofBudget, 'each', expire_during_walk)
    audit = assert_blocker_retained(manager, sha, schema, bp, sql, results, monkeypatch)
    assert 'deadline' in audit['reason']


@pytest.mark.parametrize('limit', ['rows', 'bytes'])
def test_domain_budget_exhaustion_preserves_gate(tmp_path, monkeypatch, limit):
    manager, sha, schema, bp, sql, results = source(tmp_path)
    with sqlite3.connect(manager.path) as db:
        db.execute('ALTER TABLE observations ADD COLUMN unused_payload TEXT')
        db.execute('UPDATE observations SET unused_payload=?', ('a' * 16_000,))
    sha = manager.source_provenance('source').sha256
    original = candidate._ProofBudget
    bag_rows = 2 * sum(r.row_count for r in results if r.intermediate_table_name in {
        'events', 'objects', 'event_object_relations'})
    def limited(timeout_seconds=5):
        return original(timeout_seconds,
            max_rows=bag_rows + 2 if limit == 'rows' else 100_000,
            max_bytes=64_000 if limit == 'bytes' else 32 * 1024 * 1024)
    monkeypatch.setattr(candidate, '_ProofBudget', limited)
    audit = assert_blocker_retained(manager, sha, schema, bp, sql, results, monkeypatch)
    assert ('row budget' if limit == 'rows' else 'byte budget') in audit['reason']
    assert audit['proof_budget']['retained_rows'] <= audit['proof_budget']['max_rows']
    assert (
        audit['proof_budget']['logical_bytes']
        <= audit['proof_budget']['max_logical_bytes']
    )


def test_large_source_cell_rejected_by_sqlite_before_domain_allocation(
    tmp_path, monkeypatch
):
    manager, sha, schema, bp, sql, results = source(tmp_path)
    with sqlite3.connect(manager.path) as db:
        db.execute('ALTER TABLE observations ADD COLUMN unused_payload TEXT')
        db.execute(
            "UPDATE observations SET unused_payload=? WHERE id='0'",
            ('x' * (1024 * 1024 + 1),),
        )
    sha = manager.source_provenance('source').sha256
    audit = assert_blocker_retained(manager, sha, schema, bp, sql, results, monkeypatch)
    assert audit['error_type'] == 'DataError'
    assert 'too big' in audit['reason']


@pytest.mark.parametrize(
    'payload', ['x' * (1024 * 1024 + 1), '\U0001f642' * 300_000], ids=['ascii', 'utf8']
)
def test_materialized_cell_limit_checks_characters_and_utf8_bytes(
    tmp_path, monkeypatch, payload
):
    manager, sha, schema, bp, sql, results = source(tmp_path)
    result = next(r for r in results if r.intermediate_table_name == 'events')
    result.materialized_rows[0]['activity'] = payload
    proofs, audit = candidate.source_backed_cohorts(
        manager, 'source', sha, schema, bp, sql, results, {PAIR}
    )
    assert not proofs
    assert 'cell byte budget' in audit['reason']


def test_source_hash_deadline_includes_first_read_and_prevents_source_open(
    tmp_path, monkeypatch
):
    manager, sha, schema, bp, sql, results = source(tmp_path)
    now = [0.0]
    monkeypatch.setattr(candidate, 'monotonic', lambda: now[0])
    class SlowRead:
        reads = 0
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def read(self, size):
            self.reads += 1
            assert size <= 1024 * 1024
            now[0] = 6.0
            return b'x'
    stream = SlowRead()
    path = SimpleNamespace(
        stat=lambda: SimpleNamespace(st_size=1), open=lambda mode: stream
    )
    monkeypatch.setattr(manager, 'resolve_source_path', lambda _: path)
    monkeypatch.setattr(
        manager,
        '_connect_readonly',
        lambda _: pytest.fail('source opened after hash timeout'),
    )
    audit = assert_blocker_retained(manager, sha, schema, bp, sql, results, monkeypatch)
    assert 'deadline' in audit['reason']
    assert stream.reads == 1
    assert audit['query_count'] == 0


def test_source_size_cap_rejects_before_read():
    path = SimpleNamespace(stat=lambda: SimpleNamespace(st_size=512 * 1024 * 1024 + 1),
        open=lambda _: pytest.fail('oversized source read'))
    with pytest.raises(candidate._BudgetExceeded, match='file size budget'):
        candidate._ProofBudget().source_sha256(path)


@pytest.mark.parametrize('defect', ['role', 'siblings', 'identity'])
def test_cheap_ineligible_cases_do_not_hash_or_open_source(
    tmp_path, monkeypatch, defect
):
    manager, sha, schema, bp, sql, results = source(tmp_path)
    if defect == 'role':
        bp.event_to_object_mappings[0].role_key = None
    elif defect == 'siblings':
        bp.event_to_object_mappings.append(bp.event_to_object_mappings[0].model_copy())
    else:
        bp.object_mappings[1].object_id_expression = "'constant'"
    monkeypatch.setattr(
        manager,
        'resolve_source_path',
        lambda _: pytest.fail('ineligible source hashed'),
    )
    monkeypatch.setattr(
        manager, '_connect_readonly', lambda _: pytest.fail('ineligible source opened')
    )
    proofs, audit = candidate.source_backed_cohorts(
        manager, 'source', sha, schema, bp, sql, results, {PAIR}
    )
    assert not proofs
    assert audit['status'] == 'no_eligible_blocking_pairs'
    assert audit['query_count'] == 0
