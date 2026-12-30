"""Measured TEXT/BINARY FK cohorts; no rewriting, threshold change or new facts."""

import hashlib
import sqlite3
from collections import Counter, defaultdict
from functools import lru_cache
from time import monotonic

from sqlglot import exp, parse_one
from sqlglot.errors import ParseError

from app.domain.relation_semantics import E2O_OBJECT_ROLE_KEYS
from app.validation.grounded_fanout import (
    _identity_parts,
    _join_signature,
    _pk_identity,
    _primary_key,
    _sql_signature,
)
from app.validation.schema_evidence import build_schema_evidence_catalog


class _BudgetExceeded(ValueError):
    pass


class _ProofBudget:
    """Proof-only limits; cooperative Python/I/O deadline, SQLite query interrupt.

    An individual OS read may block past the deadline. These limits do not reset
    or replace the workflow's evidence/resource ledger. Rows and logical bytes
    are charged before retaining source/output bags, domains, and expanded walks.
    """
    def __init__(self, timeout_seconds=5.0, *, max_rows=100_000,
                 max_bytes=32 * 1024 * 1024, max_source_bytes=512 * 1024 * 1024):
        self.deadline = monotonic() + max(0.0, min(timeout_seconds, 5.0))
        self.max_rows, self.max_bytes = max_rows, max_bytes
        self.max_source_bytes = max_source_bytes
        self.cell_bytes = 1024 * 1024
        self.rows = self.bytes = 0

    def check(self):
        if monotonic() >= self.deadline:
            raise _BudgetExceeded('source proof cooperative deadline exceeded')

    def each(self, items):
        self.check()
        for item in items:
            self.check()
            yield item

    def size(self, value):
        self.check()
        if isinstance(value, (str, bytes)):
            if len(value) > self.cell_bytes:
                raise _BudgetExceeded('source proof cell byte budget exceeded')
            size = (
                len(value.encode('utf-8', errors='strict'))
                if isinstance(value, str)
                else len(value)
            )
            if size > self.cell_bytes:
                raise _BudgetExceeded('source proof cell byte budget exceeded')
            return size
        if isinstance(value, dict):
            return sum(self.size(k) + self.size(v) for k, v in self.each(value.items()))
        if isinstance(value, (tuple, list)):
            return sum(self.size(v) for v in self.each(value))
        return 8

    def retain(self, row):
        self.check()
        if self.rows >= self.max_rows:
            raise _BudgetExceeded('source proof retained row budget exceeded')
        size = self.size(row)
        if self.bytes + size > self.max_bytes:
            raise _BudgetExceeded('source proof logical byte budget exceeded')
        self.rows += 1
        self.bytes += size
        return row

    def source_sha256(self, path):
        self.check()
        if path.stat().st_size > self.max_source_bytes:
            raise _BudgetExceeded('source proof source file size budget exceeded')
        digest = hashlib.sha256()
        consumed = 0
        with path.open('rb') as source:
            while True:
                self.check()
                chunk = source.read(
                    min(1024 * 1024, self.max_source_bytes - consumed + 1)
                )
                self.check()
                if not chunk:
                    break
                consumed += len(chunk)
                if consumed > self.max_source_bytes:
                    raise _BudgetExceeded(
                        'source proof source file size budget exceeded'
                    )
                digest.update(chunk)
        self.check()
        return 'sha256:' + digest.hexdigest()


def _q(value):
    return '"' + value.replace('"', '""') + '"'


@lru_cache(maxsize=128)
def _render_parts(expression):
    return tuple(_identity_parts(parse_one(expression, read='sqlite')))


def _render(expression, raw, budget):
    if len(expression) > 4096:
        raise _BudgetExceeded('source proof identity expression budget exceeded')
    budget.size(expression)
    parts = [
        raw if part is None else part for part in budget.each(_render_parts(expression))
    ]
    if sum(len(part) for part in budget.each(parts)) > budget.cell_bytes:
        raise _BudgetExceeded('source proof rendered identity byte budget exceeded')
    value = ''.join(parts)
    budget.size(value)
    return value


def _bag(rows, budget):
    bag = Counter()
    for row in budget.each(rows):
        budget.retain(row)
        bag[tuple(sorted(dict(row).items()))] += 1
    return bag


def eligible_source_pairs(schema, blueprint, required_pairs, budget):
    """Cheap structural gate before opening or rereading the source."""
    budget.check()
    catalog = build_schema_evidence_catalog(schema)
    paths = {p.evidence_id: p for p in budget.each(catalog.path_candidates)}
    cards = {c.evidence_id: c for c in budget.each(catalog.cardinalities)}
    tables = {t.name: t for t in budget.each(schema.tables)}
    eligible = set()
    for mapping in budget.each(blueprint.event_to_object_mappings):
        pair = (mapping.event_type, mapping.object_type)
        if pair not in required_pairs:
            continue
        path = paths.get(mapping.path_candidate_id)
        joins = [
            p for p in budget.each(blueprint.join_paths) if p.name == mapping.join_path
        ]
        if pair not in required_pairs or path is None or len(joins) != 1:
            continue
        siblings = [
            m
            for m in budget.each(blueprint.event_to_object_mappings)
            if (m.event_type, m.object_type) == pair
        ]
        events = [
            m for m in budget.each(blueprint.event_mappings) if m.event_type == pair[0]
        ]
        objects = [
            m
            for m in budget.each(blueprint.object_mappings)
            if m.object_type == pair[1]
        ]
        explanation = mapping.qualifier_description or (
            mapping.semantic_interpretation.rationale
            if mapping.semantic_interpretation
            else ''
        )
        if (
            len(siblings) != 1
            or len(events) != 1
            or len(objects) != 1
            or not explanation.strip()
            or mapping.qualifier_kind != 'object_role'
            or mapping.role_namespace_version != '1.0'
            or mapping.role_key not in E2O_OBJECT_ROLE_KEYS
            or mapping.qualifier != mapping.role_key
            or mapping.activity_role_interpretations
        ):
            continue
        event, obj = events[0], objects[0]
        if (
            obj.reference_sources
            or obj.identity_alias_of
            or path.source_table != event.source_table
            or path.target_table != obj.source_table
            or joins[0].base_table != event.source_table
        ):
            continue
        for expression in budget.each(
            (
                event.event_id_expression,
                obj.object_id_expression,
                event.event_source_key_expression or '',
                mapping.object_id_expression,
            )
        ):
            if len(expression) > 4096:
                raise _BudgetExceeded(
                    'source proof identity expression budget exceeded'
                )
        if not _pk_identity(
            event.event_id_expression, tables[event.source_table]
        ) or not _pk_identity(obj.object_id_expression, tables[obj.source_table]):
            continue
        source_expr = (
            event.event_source_key_expression
            or f'{event.source_table}.{_primary_key(tables[event.source_table])[0]}'
        )
        if not _pk_identity(source_expr, tables[event.source_table]):
            continue
        if (
            not 1 <= len(path.steps) <= 2
            or path.steps[0].direction != 'reverse'
            or any(s.direction != 'forward' for s in budget.each(path.steps[1:]))
        ):
            continue
        if len(path.path_tables) != len(set(path.path_tables)) or len(
            joins[0].joins
        ) != len(path.steps):
            continue
        valid = True
        for authored, step in budget.each(zip(joins[0].joins, path.steps, strict=True)):
            card = cards.get(step.cardinality_evidence_id)
            if (
                card is None
                or step.relation_basis != 'declared_foreign_key'
                or authored.table != step.target_table
                or authored.join_type not in {None, 'inner', 'left'}
                or _join_signature(authored.condition)
                != _join_signature(step.condition)
            ):
                valid = False
                break
            expected = (
                (card.target_table, card.source_table)
                if step.direction == 'reverse'
                else (card.source_table, card.target_table)
            )
            if (
                (step.source_table, step.target_table) != expected
                or len(card.source_columns) != 1
                or card.target_columns != _primary_key(tables[card.target_table])
            ):
                valid = False
                break
            for name, column in budget.each(
                (
                    (card.source_table, card.source_columns[0]),
                    (card.target_table, card.target_columns[0]),
                )
            ):
                if (
                    next(
                        (
                            c.data_type.upper().strip()
                            for c in budget.each(tables[name].columns)
                            if c.name == column
                        ),
                        None,
                    )
                    != 'TEXT'
                ):
                    valid = False
        if valid:
            eligible.add(pair)
    return eligible


def source_backed_cohorts(
    manager,
    dataset_id,
    expected_sha256,
    schema,
    blueprint,
    sql_result,
    results,
    required_pairs,
    *,
    timeout_seconds=5.0,
):
    """Optional bounded source proof; all failures preserve the existing gates."""
    from app.datasets.manager import DatasetError, DatasetManager
    started = monotonic()
    budget = _ProofBudget(timeout_seconds)
    audit = {'method': 'complete_binary_text_fk_cohort@1', 'query_count': 0}
    connection = None
    proofs = {}
    try:
        if (
            not isinstance(manager, DatasetManager)
            or not dataset_id
            or not expected_sha256
            or sql_result.mode != 'deterministic'
        ):
            audit['status'] = 'missing_trusted_source_context'
            return {}, audit
        eligible = eligible_source_pairs(schema, blueprint, required_pairs, budget)
        if not eligible:
            audit['status'] = 'no_eligible_blocking_pairs'
            return {}, audit
        audit['eligible_pairs'] = [list(pair) for pair in sorted(eligible)]
        audit['expected_source_sha256'] = expected_sha256
        metadata = manager.load_metadata(dataset_id)
        source_path = manager.resolve_source_path(metadata)
        budget.check()
        audit['source_sha256_before'] = budget.source_sha256(source_path)
        if audit['source_sha256_before'] != expected_sha256:
            raise ValueError('source SHA differs before proof')
        connection = manager._connect_readonly(metadata)
        budget.check()
        connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, budget.cell_bytes)
        connection.execute('PRAGMA query_only=ON')
        audit['deadline_ms'] = min(timeout_seconds, 5.0) * 1000
        connection.set_progress_handler(
            lambda: int(monotonic() >= budget.deadline), 1000
        )

        def count_query(_statement):
            audit['query_count'] += 1
        connection.set_trace_callback(count_query)
        proofs, detail = measured_source_cohorts(
            connection,
            schema,
            blueprint,
            sql_result,
            results,
            required_pairs=eligible,
            budget=budget,
        )
        audit.update(detail)
        budget.check()
        if connection.execute('PRAGMA query_only').fetchone()[0] != 1:
            raise ValueError('source connection lost query_only')
        audit['query_only_verified'] = True
        if (
            manager.resolve_source_path(manager.load_metadata(dataset_id))
            != source_path
        ):
            raise ValueError('source path differs after proof')
        audit['source_sha256_after'] = budget.source_sha256(source_path)
        if audit['source_sha256_after'] != expected_sha256:
            raise ValueError('source SHA differs after proof')
        budget.check()
        audit['status'] = 'proved' if proofs else 'unproven'
        return proofs, audit
    except (
        sqlite3.Error,
        DatasetError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        ParseError,
        StopIteration,
    ) as exc:
        audit.update(status='unproven', error_type=type(exc).__name__, reason=str(exc))
        return {}, audit
    finally:
        if connection is not None:
            try:
                try:
                    connection.set_progress_handler(None, 0)
                    connection.set_trace_callback(None)
                finally:
                    connection.close()
            except sqlite3.Error as exc:
                proofs.clear()
                audit.update(
                    status='unproven', error_type=type(exc).__name__, reason=str(exc)
                )
        audit['elapsed_ms'] = round((monotonic() - started) * 1000, 3)
        audit['proof_budget'] = {
            'retained_rows': budget.rows,
            'logical_bytes': budget.bytes,
            'max_rows': budget.max_rows,
            'max_logical_bytes': budget.max_bytes,
            'max_cell_bytes': budget.cell_bytes,
            'max_source_bytes': budget.max_source_bytes,
            'deadline_kind': (
                'cooperative Python and file reads; SQLite progress interrupt; '
                'no OS read latency guarantee'
            ),
        }


def measured_source_cohorts(
    connection,
    schema,
    blueprint,
    sql_result,
    results,
    *,
    required_pairs=None,
    budget=None,
):
    """Reexecute complete source-bound tables and independently walk exact FKs.

    Only one reverse expansion followed by zero/one forward hop is supported.
    Failed/unknown cases return no proof; ordinary materialized gates remain.
    The caller supplies a read-only source connection, never a stored proof dict.
    """
    from app.agents.sql_generation import (
        _event_object_relations_sql,
        _events_sql,
        _objects_sql,
    )
    from app.validation.o2o_endpoints import (
        _rewrite_target_expression_through_fk,
        schema_foreign_keys,
    )
    from app.validation.sql_execution import _read_only_query

    budget = budget or _ProofBudget()
    budget.check()
    connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, budget.cell_bytes)
    audit = {'method': 'complete_binary_text_fk_cohort@1', 'rejected': {}}
    proofs = {}
    if (
        sql_result.mode != 'deterministic'
        or connection.execute('PRAGMA query_only').fetchone()[0] != 1
    ):
        return proofs, audit
    if connection.execute('PRAGMA encoding').fetchone()[0] != 'UTF-8':
        return proofs, audit
    expected = {
        'events': _events_sql(schema, blueprint),
        'objects': _objects_sql(blueprint),
        'event_object_relations': _event_object_relations_sql(blueprint),
    }
    materialized = {}
    for name, query in budget.each(expected.items()):
        budget.size(query)
        found = [r for r in budget.each(results) if r.intermediate_table_name == name]
        if len(found) != 1:
            return {}, audit
        r = found[0]
        budget.size(r.sql)
        if (
            not r.success
            or r.row_count != len(r.materialized_rows)
            or r.diagnostics.get('materialization_complete') is not True
            or _sql_signature(r.sql) != _sql_signature(query)
        ):
            return {}, audit
        cursor = connection.execute(_read_only_query(query))
        names = [d[0] for d in budget.each(cursor.description)]
        if _bag(
            (dict(zip(names, row, strict=False)) for row in budget.each(cursor)), budget
        ) != _bag(r.materialized_rows, budget):
            return {}, audit
        materialized[name] = r.materialized_rows
    catalog = build_schema_evidence_catalog(schema)
    paths = {p.evidence_id: p for p in budget.each(catalog.path_candidates)}
    cards = {c.evidence_id: c for c in budget.each(catalog.cardinalities)}
    tables = {t.name: t for t in budget.each(schema.tables)}
    domains = {}

    def domain(name):
        budget.check()
        if name in domains:
            return domains[name]
        table = tables[name]
        pk = _primary_key(table)
        actual = list(budget.each(connection.execute(f'PRAGMA table_info({_q(name)})')))
        if (
            len(pk) != 1
            or [r[1] for r in budget.each(sorted(actual, key=lambda r: r[5])) if r[5]]
            != pk
        ):
            raise ValueError('scalar source PK differs')
        ddl = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (name,)
        ).fetchone()[0]
        budget.size(ddl)
        columns = {
            c.name: c
            for c in budget.each(parse_one(ddl, read='sqlite').find_all(exp.ColumnDef))
        }
        names = [r[1] for r in budget.each(actual)]
        rows, keys = [], set()
        for row in budget.each(connection.execute(f'SELECT * FROM {_q(name)}')):
            budget.retain(tuple(row))
            row = dict(zip(names, row, strict=False))
            key = row[pk[0]]
            if not isinstance(key, str) or key in keys:
                raise ValueError('non-TEXT/null/duplicate source PK')
            keys.add(key)
            rows.append(row)
        domains[name] = (rows, pk[0], columns, actual)
        return domains[name]

    def binary_column(name, column):
        budget.check()
        rows, _, columns, actual = domain(name)
        info = next(r for r in budget.each(actual) if r[1] == column)
        if info[2].upper().strip() != 'TEXT':
            raise ValueError('non-TEXT affinity')
        for constraint in budget.each(columns[column].args.get('constraints', [])):
            if (
                isinstance(constraint.kind, exp.CollateColumnConstraint)
                and constraint.kind.this.name.upper() != 'BINARY'
            ):
                raise ValueError('non-BINARY column collation')
        for index in budget.each(connection.execute(f'PRAGMA index_list({_q(name)})')):
            if index[3] == 'pk':
                if any(
                    r[2] == column and r[4].upper() != 'BINARY'
                    for r in budget.each(
                        connection.execute(f'PRAGMA index_xinfo({_q(index[1])})')
                    )
                ):
                    raise ValueError('non-BINARY PK index')
        if any(
            row[column] is not None and not isinstance(row[column], str)
            for row in budget.each(rows)
        ):
            raise ValueError('mixed source storage')
        for row in budget.each(rows):
            if row[column] is not None:
                budget.size(row[column])

    for mapping in budget.each(blueprint.event_to_object_mappings):
        key = (mapping.event_type,mapping.object_type)
        if required_pairs is not None and key not in required_pairs:
            continue
        try:
            siblings = [
                m
                for m in budget.each(blueprint.event_to_object_mappings)
                if (m.event_type, m.object_type) == key
            ]
            events = [
                m
                for m in budget.each(blueprint.event_mappings)
                if m.event_type == key[0]
            ]
            objects = [
                m
                for m in budget.each(blueprint.object_mappings)
                if m.object_type == key[1]
            ]
            joins = [
                j
                for j in budget.each(blueprint.join_paths)
                if j.name == mapping.join_path
            ]
            candidate = paths.get(mapping.path_candidate_id)
            if (
                len(siblings) != 1
                or len(events) != 1
                or len(objects) != 1
                or len(joins) != 1
                or candidate is None
            ):
                continue
            event,obj,path=events[0],objects[0],joins[0]
            explanation = mapping.qualifier_description or (
                mapping.semantic_interpretation.rationale
                if mapping.semantic_interpretation
                else ''
            )
            if (
                not explanation
                or mapping.qualifier_kind != 'object_role'
                or mapping.role_namespace_version != '1.0'
                or mapping.role_key not in E2O_OBJECT_ROLE_KEYS
                or mapping.qualifier != mapping.role_key
                or mapping.activity_role_interpretations
            ):
                continue
            if (
                obj.reference_sources
                or obj.identity_alias_of
                or not 1 <= len(candidate.steps) <= 2
                or candidate.steps[0].direction != 'reverse'
                or any(
                    s.direction != 'forward' for s in budget.each(candidate.steps[1:])
                )
                or len(set(candidate.path_tables)) != len(candidate.path_tables)
            ):
                continue
            if (
                candidate.source_table != event.source_table
                or candidate.target_table != obj.source_table
                or path.base_table != event.source_table
                or len(path.joins) != len(candidate.steps)
            ):
                continue
            if not _pk_identity(
                event.event_id_expression, tables[event.source_table]
            ) or not _pk_identity(obj.object_id_expression, tables[obj.source_table]):
                continue
            source_expr = (
                event.event_source_key_expression
                or f'{event.source_table}.{_primary_key(tables[event.source_table])[0]}'
            )
            if not _pk_identity(source_expr,tables[event.source_table]):
                continue
            hop_proofs=[]
            for authored, step in budget.each(
                zip(path.joins, candidate.steps, strict=True)
            ):
                c=cards.get(step.cardinality_evidence_id)
                if (
                    c is None
                    or step.relation_basis != 'declared_foreign_key'
                    or authored.table != step.target_table
                    or authored.join_type not in {None, 'inner', 'left'}
                    or _join_signature(authored.condition)
                    != _join_signature(step.condition)
                    or len(c.source_columns) != 1
                    or c.target_columns != _primary_key(tables[c.target_table])
                ):
                    raise ValueError('not exact declared scalar FK/PK')
                child,parent=c.source_table,c.target_table
                local,remote=c.source_columns[0],c.target_columns[0]
                binary_column(child, local)
                binary_column(parent, remote)
                fk = list(
                    budget.each(
                        connection.execute(f'PRAGMA foreign_key_list({_q(child)})')
                    )
                )
                matches = [
                    r
                    for r in budget.each(fk)
                    if r[2] == parent and r[3] == local and r[4] == remote
                ]
                if (
                    len(matches) != 1
                    or sum(r[0] == matches[0][0] for r in budget.each(fk)) != 1
                ):
                    raise ValueError('actual source FK differs')
                children, _, _, info = domain(child)
                parents, _, _, _ = domain(parent)
                parent_keys={r[remote] for r in budget.each(parents)}
                if any(
                    r[local] is not None and r[local] not in parent_keys
                    for r in budget.each(children)
                ):
                    raise ValueError('orphan source FK')
                hop_proofs.append(
                    {
                        'child': child,
                        'column': local,
                        'parent': parent,
                        'rows': len(children),
                        'nonnull': sum(
                            r[local] is not None for r in budget.each(children)
                        ),
                        'nullable': not next(
                            r[3] or r[5] for r in budget.each(info) if r[1] == local
                        ),
                    }
                )
            for name in budget.each(candidate.path_tables):
                binary_column(name,domain(name)[1])
            final=cards[candidate.steps[-1].cardinality_evidence_id]
            compatible=_sql_signature(mapping.object_id_expression)==_sql_signature(obj.object_id_expression)
            if candidate.steps[-1].direction=='forward':
                fks = [
                    fk
                    for fk in budget.each(schema_foreign_keys(schema))
                    if fk.source_table == final.source_table
                    and fk.source_columns == list(final.source_columns)
                    and fk.target_table == final.target_table
                    and fk.target_columns == list(final.target_columns)
                ]
                compatible = compatible or (
                    len(fks) == 1
                    and _sql_signature(mapping.object_id_expression)
                    == _sql_signature(
                        _rewrite_target_expression_through_fk(
                            obj.object_id_expression, obj.source_table, fks[0]
                        )
                    )
                )
            if not compatible:
                continue
            erows, epk, _, _ = domain(event.source_table)
            orows, opk, _, _ = domain(obj.source_table)
            binary_column(event.source_table, epk)
            binary_column(obj.source_table, opk)
            object_ids = {
                r[opk]: _render(obj.object_id_expression, r[opk], budget)
                for r in budget.each(orows)
            }
            source_ids={raw: value for raw, value in budget.each(object_ids.items())}
            if obj.namespace_id:
                object_ids = {
                    raw: budget.retain(
                        f'{len(obj.object_type)}:{obj.object_type}:{value}'
                    )
                    for raw, value in budget.each(object_ids.items())
                }
            actual_objects = (
                r
                for r in budget.each(materialized['objects'])
                if r['object_type'] == obj.object_type
            )
            wanted_objects = (
                {
                    'object_id': oid,
                    'object_type': obj.object_type,
                    'source_table': obj.source_table,
                    'source_pk': source_ids[raw],
                }
                for raw, oid in budget.each(object_ids.items())
            )
            if _bag(actual_objects, budget) != _bag(wanted_objects, budget) or len(
                set(budget.each(object_ids.values()))
            ) != len(orows):
                raise ValueError('object PK/output bijection differs')
            event_by_source = {
                _render(source_expr, r[epk], budget): r for r in budget.each(erows)
            }
            selected = [
                r
                for r in budget.each(materialized['events'])
                if r['event_type'] == event.event_type
            ]
            if len({r['source_pk'] for r in budget.each(selected)}) != len(
                selected
            ) or len({r['event_id'] for r in budget.each(selected)}) != len(selected):
                raise ValueError('nonbijective event IDs')
            walks=[]
            for row in budget.each(selected):
                raw=event_by_source.get(row['source_pk'])
                if (
                    raw is None
                    or row['source_table'] != event.source_table
                    or row['event_id']
                    != _render(event.event_id_expression, raw[epk], budget)
                ):
                    raise ValueError('event PK/output bijection differs')
                budget.retain((row['event_id'], event.source_table, raw[epk]))
                walks.append((row['event_id'],{event.source_table:raw}))
            for authored, step in budget.each(
                zip(path.joins, candidate.steps, strict=True)
            ):
                c=cards[step.cardinality_evidence_id]
                left, right = (
                    (c.target_columns[0], c.source_columns[0])
                    if step.direction == 'reverse'
                    else (c.source_columns[0], c.target_columns[0])
                )
                index=defaultdict(list)
                for row in budget.each(domain(step.target_table)[0]):
                    if row[right] is not None:
                        index[row[right]].append(row)
                following=[]
                for eid,bound in budget.each(walks):
                    source=bound[step.source_table]
                    targets = (
                        index.get(source[left], [])
                        if source is not None and source[left] is not None
                        else []
                    )
                    for target in budget.each(
                        targets or ([None] if authored.join_type == 'left' else [])
                    ):
                        budget.retain(
                            (
                                eid,
                                step.target_table,
                                target[domain(step.target_table)[1]]
                                if target is not None
                                else None,
                            )
                        )
                        following.append((eid,{**bound,step.target_table:target}))
                walks=following
            expected_rows = Counter(
                (
                    eid,
                    object_ids[row[obj.source_table][opk]],
                    obj.object_type,
                    mapping.qualifier,
                )
                for eid, row in budget.each(walks)
                if row[obj.source_table] is not None
            )
            event_ids={r['event_id'] for r in budget.each(selected)}
            actual_rows = Counter(
                (r['event_id'], r['object_id'], r['object_type'], r['qualifier'])
                for r in budget.each(materialized['event_object_relations'])
                if r['event_id'] in event_ids and r['object_type'] == obj.object_type
            )
            if expected_rows != actual_rows or any(
                n != 1 for n in budget.each(expected_rows.values())
            ):
                raise ValueError('declared cohort/output bag differs or duplicates')
            empty_optional = (
                not expected_rows
                and bool(selected)
                and bool(orows)
                and mapping.role_key == 'reference'
                and event.event_type not in obj.expected_lifecycle_coverage
                and len(candidate.steps) == 2
                and candidate.steps[-1].direction == 'forward'
                and all(j.join_type == 'left' for j in budget.each(path.joins))
                and hop_proofs[-1]['nullable']
                and hop_proofs[-1]['nonnull'] == 0
            )
            proofs[key] = {
                'basis': 'measured_declared_fk_binary_text_cohort',
                'path_candidate_id': candidate.evidence_id,
                'complete_source_materialized_bags_equal': True,
                'scalar_PK_output_bijections': True,
                'storage': 'TEXT',
                'collation': 'BINARY',
                'encoding': 'UTF-8',
                'declared_fk_hops': hop_proofs,
                'cohort_relations': sum(budget.each(expected_rows.values())),
                'empty_optional_reference': empty_optional,
                'explicit_source_role': explanation,
                'business_semantics_independently_verified': False,
            }
        except _BudgetExceeded:
            raise
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            audit['rejected'][' -> '.join(key)] = str(exc)
    budget.check()
    return proofs,audit
