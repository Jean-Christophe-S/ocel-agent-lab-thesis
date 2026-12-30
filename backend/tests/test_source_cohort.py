"""Inert integration tests: real SQLite source, real compiler and full bags."""
import sqlite3

import pytest
from test_grounded_cohort_fanout import _fixture

from app.agents.sql_generation import SQLGenerationAgent
from app.domain.models import SQLExecutionResult
from app.validation import source_cohort as candidate
from app.validation.sql_execution import _read_only_query
from app.validation.timestamps import normalize_timestamp


def fixture(
    *, empty=False, namespace=False, collate='BINARY', missing_fk=False, blob=False
):
    schema, bp = _fixture()
    for table in schema.tables:
        for col in table.columns:
            col.data_type = 'TEXT'
    for step in bp.join_paths[0].joins:
        step.join_type = 'left'
    bp.object_mappings[1].namespace_id = namespace
    if empty:
        bp.event_to_object_mappings[0] = bp.event_to_object_mappings[0].model_copy(
            update={'qualifier': 'reference', 'role_key': 'reference'}
        )
    db = sqlite3.connect(':memory:')
    db.row_factory = sqlite3.Row
    db.create_function('ocel_timestamp',2,normalize_timestamp,deterministic=True)
    fk='' if missing_fk else ', FOREIGN KEY(entity_id) REFERENCES entities(id)'
    db.executescript(
        'CREATE TABLE snapshots(id TEXT PRIMARY KEY,occurred_at TEXT);'
        'CREATE TABLE entities(id TEXT PRIMARY KEY COLLATE ' + collate + ');'
        'CREATE TABLE observations(id TEXT PRIMARY KEY,snapshot_id TEXT,'
        'entity_id TEXT,other_snapshot TEXT,'
        'FOREIGN KEY(snapshot_id) REFERENCES snapshots(id)' + fk + ');'
    )
    db.execute('INSERT INTO snapshots VALUES (?,?)',('S','2025-01-01T00:00:00Z'))
    keys=['node:'+str(i) for i in range(30)]
    if blob:
        keys[0] = sqlite3.Binary(b'blob')
    db.executemany('INSERT INTO entities VALUES (?)', [(k,) for k in keys])
    db.executemany(
        'INSERT INTO observations VALUES (?,?,?,?)',
        [(str(i), 'S', None if empty else k, 'S') for i, k in enumerate(keys)],
    )
    sql = SQLGenerationAgent().run(schema, bp)
    results = []
    for index, (statement, name) in enumerate(
        zip(sql.generated_sql_statements, sql.intermediate_tables, strict=True)
    ):
        cur = db.execute(_read_only_query(statement))
        rows = [dict(r) for r in cur]
        results.append(SQLExecutionResult(statement_index=index,execution_time_ms=0,intermediate_table_name=name.name,sql=statement,success=True,row_count=len(rows),materialized_rows=rows,preview_rows=rows[:2],diagnostics={'materialization_complete':True}))
    db.execute('PRAGMA query_only=ON')
    return db,schema,bp,sql,results


@pytest.mark.parametrize('namespace',[False,True])
def test_text_left_cohort_independent_source_bag_and_pk_bijection(namespace):
    db,schema,bp,sql,results=fixture(namespace=namespace)
    with db:
        proofs,audit=candidate.measured_source_cohorts(db,schema,bp,sql,results)
    proof=proofs[('Snapshot observed','Entity')]
    assert proof['cohort_relations']==30
    assert proof['complete_source_materialized_bags_equal']
    assert not proof['business_semantics_independently_verified']
    assert audit['rejected']=={}


def test_empty_optional_is_positive_source_absence_proof():
    db,schema,bp,sql,results=fixture(empty=True)
    proofs,_=candidate.measured_source_cohorts(db,schema,bp,sql,results)
    proof=proofs[('Snapshot observed','Entity')]
    assert proof['empty_optional_reference']
    assert proof['declared_fk_hops'][-1]['nonnull']==0
    assert proof['declared_fk_hops'][-1]['rows']==30


@pytest.mark.parametrize('defect',['NOCASE','missing_fk','blob','duplicate_output','dropped_output','wrong_join','not_readonly','not_deterministic','unavailable_path','unexpected_qualifier','orphan'])
def test_unproven_sources_or_modified_bags_never_get_exemption(defect):
    db, schema, bp, sql, results = fixture(
        collate='NOCASE' if defect == 'NOCASE' else 'BINARY',
        missing_fk=defect == 'missing_fk',
        blob=defect == 'blob',
    )
    if defect in {'duplicate_output', 'dropped_output', 'unexpected_qualifier'}:
        r = next(
            r for r in results if r.intermediate_table_name == 'event_object_relations'
        )
        if defect == 'duplicate_output':
            r.materialized_rows.append(dict(r.materialized_rows[0]))
        elif defect == 'dropped_output':
            r.materialized_rows.pop()
        else:
            r.materialized_rows[0]['qualifier'] = 'invented'
        r.row_count = len(r.materialized_rows)
    elif defect == 'wrong_join':
        bp.join_paths[0].joins[0].condition = 'observations.id = snapshots.id'
    elif defect == 'not_readonly':
        db.execute('PRAGMA query_only=OFF')
    elif defect == 'not_deterministic':
        sql = sql.model_copy(update={'mode': 'llm'})
    elif defect == 'unavailable_path':
        bp.event_to_object_mappings[0].path_candidate_id = 'invented'
    elif defect == 'orphan':
        db.execute('PRAGMA query_only=OFF')
        db.execute("UPDATE observations SET entity_id='absent' WHERE id='0'")
        db.execute('PRAGMA query_only=ON')
    proofs,_=candidate.measured_source_cohorts(db,schema,bp,sql,results)
    assert ('Snapshot observed','Entity') not in proofs
