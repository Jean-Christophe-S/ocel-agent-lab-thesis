"""Production-ready regression tests: no import of a historical source file.

The reference is the SAME compiler with only its compile-time AST allowance
raised, disabling conditional shape compaction. The reference SQL is asserted
uncompacted. Every tested sandbox still uses the unchanged actual policy. The
reference runs only through read-only SQLite against the synthetic fixture;
there is no high-cap sandbox execution and no production policy modification.
"""

import hashlib
import sqlite3

import pytest
from test_evidence_probes import _request

from app.domain.models import SchemaContext
from app.evidence.models import EvidencePolicy, EvidenceQuestionType, EvidenceRequest
from app.evidence.probes import DeterministicProbeCompiler
from app.evidence.signatures import evidence_request_signature, stable_signature
from app.evidence.sql_sandbox import EvidenceSecurityError, EvidenceSQLSandbox

KEYS = [f"k{i}" for i in range(1, 8)]
PAYLOAD = [f"p{i}" for i in range(1, 8)]
COLS = KEYS + PAYLOAD


def reference_compile(request, schema, policy):
    reference_policy = policy.model_copy(update={"max_ast_nodes": 10000})
    assert reference_policy.model_dump(exclude={"max_ast_nodes"}) == policy.model_dump(
        exclude={"max_ast_nodes"}
    )
    query = DeterministicProbeCompiler().compile(request, schema, reference_policy)
    assert " ON " in query.sql and " USING " not in query.sql
    return query


def reference_rows(source, query):
    # A fixture-only equivalence oracle, not a sandbox/policy exception.
    # The unchanged literal LIMIT is part of the reference SELECT itself.
    with sqlite3.connect(
        source.resolve().as_uri() + "?mode=ro", uri=True
    ) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")
        return [dict(row) for row in connection.execute(query.sql, query.parameters)]


def case(
    tmp_path,
    *,
    left="TEXT COLLATE BINARY",
    right="TEXT COLLATE BINARY",
    different=False,
):
    source = tmp_path / "sample.sqlite"
    target_cols = [f"t_{c}" for c in COLS] if different else COLS
    with sqlite3.connect(source) as c:
        for table, cols, first in [("a", COLS, left), ("b", target_cols, right)]:
            definitions = ", ".join(
                '"' + name + '" ' + (first if i == 0 else "TEXT")
                for i, name in enumerate(cols)
            )
            c.execute(f'CREATE TABLE "{table}" ({definitions})')
        source_rows = [
            ["Key", *map(str, range(2, 8)), *["x", None, "10", "3.14", "", "0", "z"]]
        ] * 2
        target_rows = [
            ["key", *map(str, range(2, 8)), *["y", None, "11", "3.15", "", "1", "z"]],
            ["Key", *map(str, range(2, 8)), *["a", None, "12", "3.16", "", "2", "z"]],
        ]
        # Same first six dimensions, different seventh must NEVER match.
        target_rows.append(["Key", *map(str, range(2, 7)), "WRONG", *["bad"] * 7])
        # A full tuple containing NULL never becomes an equality-join match.
        null_row = [None, *map(str, range(2, 8)), *["null"] * 7]
        source_rows.append(null_row)
        target_rows.append(null_row)
        c.executemany("INSERT INTO a VALUES(" + ",".join("?" * 14) + ")", source_rows)
        c.executemany("INSERT INTO b VALUES(" + ",".join("?" * 14) + ")", target_rows)
    digest = "sha256:" + hashlib.sha256(source.read_bytes()).hexdigest()
    payload = _request(
        EvidenceQuestionType.DOCUMENT_FLOW,
        ["a", "b"],
        {"a": COLS, "b": target_cols},
        digest,
    ).model_dump(mode="json")
    payload["join_key_columns"] = {"a": KEYS, "b": target_cols[:7]}
    request = EvidenceRequest.model_validate(payload)
    schema = SchemaContext.model_validate(
        {
            "tables": [
                {
                    "name": table,
                    "columns": [{"name": col, "data_type": "TEXT"} for col in cols],
                }
                for table, cols in [("a", COLS), ("b", target_cols)]
            ]
        }
    )
    return source, schema, request


def execute(source, query, policy, request):
    return EvidenceSQLSandbox([source.parent]).execute(
        source,
        query,
        policy,
        request_id=request.request_id,
        request_signature=evidence_request_signature(request),
        evidence_id="sample",
        expected_dataset_hash=request.dataset_hash,
    )


@pytest.mark.parametrize(
    "left,right",
    [
        ("TEXT COLLATE BINARY", "TEXT COLLATE BINARY"),
        ("TEXT COLLATE NOCASE", "TEXT COLLATE BINARY"),
        ("TEXT COLLATE BINARY", "TEXT COLLATE NOCASE"),
        ("TEXT COLLATE RTRIM", "TEXT COLLATE BINARY"),
        ("NUMERIC", "TEXT COLLATE BINARY"),
        ("TEXT COLLATE BINARY", "NUMERIC"),
    ],
)
def test_same_full_payload_tuple_order_duplicates_null_and_collation(
    tmp_path, left, right
):
    source, schema, request = case(tmp_path, left=left, right=right)
    before = request.model_dump(mode="json")
    policy = EvidencePolicy()
    original = reference_compile(request, schema, policy)
    compact = DeterministicProbeCompiler().compile(request, schema, policy)
    sandbox = EvidenceSQLSandbox([tmp_path])
    with pytest.raises(EvidenceSecurityError, match="AST complexity"):
        sandbox.validate(original, policy)
    validated = sandbox.validate(compact, policy)
    assert validated.ast_nodes == 245 and validated.joins == 1 and validated.ctes == 0
    assert "USING (" in compact.sql
    raw = execute(source, compact, policy, request)
    control = reference_rows(source, original)[: raw.rows_returned]
    assert raw.rows == control and raw.result_digest == stable_signature(control)
    assert all(len(row) == 28 for row in raw.rows)
    assert all(
        row["source_value_7_k7"] != "WRONG" and row["target_value_7_k7"] != "WRONG"
        for row in raw.rows
    )
    assert raw.rows_returned == (4 if "NOCASE" in left else 2)
    assert request.model_dump(mode="json") == before
    assert compact.tables == original.tables and compact.columns == original.columns


def test_runtime_row_cell_byte_limits_still_truncate_identically(tmp_path):
    source, schema, request = case(tmp_path, left="TEXT COLLATE NOCASE")
    policy = EvidencePolicy(max_cells_per_query=56)
    compact = DeterministicProbeCompiler().compile(request, schema, policy)
    original = reference_compile(request, schema, policy)
    raw = execute(source, compact, policy, request)
    control = reference_rows(source, original)[: raw.rows_returned]
    assert raw.rows == control and raw.rows_returned == 2
    assert raw.truncated and len(reference_rows(source, original)) > raw.rows_returned


def test_lower_ast_cap_still_blocks_no_security_limit_relaxation(tmp_path):
    _, schema, request = case(tmp_path)
    policy = EvidencePolicy(max_ast_nodes=244)
    query = DeterministicProbeCompiler().compile(request, schema, policy)
    with pytest.raises(EvidenceSecurityError) as caught:
        EvidenceSQLSandbox([tmp_path]).validate(query, policy)
    assert caught.value.code == "ast_complexity_exceeded"


def test_different_positional_key_names_keep_previous_shape_and_block(tmp_path):
    _, schema, request = case(tmp_path, different=True)
    policy = EvidencePolicy()
    original = reference_compile(request, schema, policy)
    query = DeterministicProbeCompiler().compile(request, schema, policy)
    assert query.sql == original.sql
    with pytest.raises(EvidenceSecurityError) as caught:
        EvidenceSQLSandbox([tmp_path]).validate(query, policy)
    assert caught.value.code == "ast_complexity_exceeded"


def test_previously_valid_shape_and_signature_are_not_rewritten(tmp_path):
    _, schema, request = case(tmp_path)
    policy = EvidencePolicy(max_ast_nodes=400)
    original = reference_compile(request, schema, policy)
    query = DeterministicProbeCompiler().compile(request, schema, policy)
    assert query == original


@pytest.mark.parametrize(
    "left,right,value",
    [
        ("TEXT COLLATE RTRIM", "TEXT COLLATE BINARY", "Key "),
        ("NUMERIC", "TEXT COLLATE BINARY", "01"),
        ("TEXT COLLATE BINARY", "NUMERIC", "01"),
    ],
)
def test_real_rtrim_and_numeric_affinity_preserve_original_comparison(
    tmp_path, left, right, value
):
    source, schema, request = case(tmp_path, left=left, right=right)
    with sqlite3.connect(source) as connection:
        connection.execute("UPDATE a SET k1=? WHERE k1 IS NOT NULL", (value,))
        connection.execute(
            "UPDATE b SET k1=? WHERE k1 IS NOT NULL",
            ("Key" if "RTRIM" in left else "1",),
        )
    request = request.model_copy(
        update={
            "dataset_hash": "sha256:" + hashlib.sha256(source.read_bytes()).hexdigest()
        }
    )
    policy = EvidencePolicy()
    compact = DeterministicProbeCompiler().compile(request, schema, policy)
    original = reference_compile(request, schema, policy)
    raw = execute(source, compact, policy, request)
    control = reference_rows(source, original)[: raw.rows_returned]
    assert raw.rows == control and raw.result_digest == stable_signature(control)
    assert raw.rows_returned == 4


def test_explicit_sample_limit_is_preserved(tmp_path):
    source, schema, request = case(tmp_path, left="TEXT COLLATE NOCASE")
    request = request.model_copy(update={"parameters": {"limit": 1}})
    policy = EvidencePolicy()
    compact = DeterministicProbeCompiler().compile(request, schema, policy)
    original = reference_compile(request, schema, policy)
    raw = execute(source, compact, policy, request)
    control = reference_rows(source, original)[: raw.rows_returned]
    assert raw.rows == control and raw.rows_returned == 1
    assert compact.sql.endswith("LIMIT 1")


def test_using_cannot_bypass_column_allowlist(tmp_path):
    source, schema, request = case(tmp_path)
    with sqlite3.connect(source) as connection:
        connection.execute('ALTER TABLE a ADD COLUMN hidden TEXT DEFAULT "x"')
        connection.execute('ALTER TABLE b ADD COLUMN hidden TEXT DEFAULT "x"')
    request = request.model_copy(
        update={
            "dataset_hash": "sha256:" + hashlib.sha256(source.read_bytes()).hexdigest()
        }
    )
    policy = EvidencePolicy()
    query = DeterministicProbeCompiler().compile(request, schema, policy)
    poisoned = query.model_copy(
        update={"sql": query.sql.replace("USING (", 'USING ("hidden", ')}
    )
    with pytest.raises(EvidenceSecurityError) as caught:
        execute(source, poisoned, policy, request)
    assert caught.value.code == "column_not_allowed"
