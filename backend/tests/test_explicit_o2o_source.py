"""Explicit scalar rows enrich JSON identities without pairing arrays."""

import copy
import hashlib
import sqlite3

import pytest
from pydantic import ValidationError

from app.agents.sql_generation import SQLGenerationAgent
from app.datasets.manager import DatasetManager
from app.domain.models import (
    ExplicitRelationSource,
    ExtractionBlueprint,
    ObjectObjectMapping,
)
from app.evidence.budget import EvidenceBudgetTracker
from app.evidence.models import (
    EvidenceAccessScope,
    EvidencePolicy,
    EvidenceQuestionType,
    EvidenceRequest,
    EvidenceResultShape,
    EvidenceStage,
)
from app.evidence.registry import SOURCE_KEY
from app.evidence.service import EvidenceProbeService
from app.evidence.sql_sandbox import EvidenceSQLSandbox
from app.evidence.store import EvidenceStore
from app.ocel import OCELExporter, intermediate_tables_from_sql_execution_results
from app.ocel.exporters import OCEL2ExportError
from app.validation.materialized_data import MaterializedDataValidator
from app.validation.sql_execution import SQLExecutionTool
from app.validation.validators import BlueprintConsistencyValidator


def setup(tmp_path, *, json_source=True, json_target=False, namespace=False, rows=None):
    folder = tmp_path / "opaque"
    folder.mkdir()
    (folder / "dataset.yaml").write_text(
        "id: opaque\nname: Opaque\ndescription: Scalar pair test\n"
        "database: source.sqlite\ntables: {}\n",
        encoding="utf-8",
    )
    path = folder / "source.sqlite"
    with sqlite3.connect(path) as connection:
        connection.executescript(
            "CREATE TABLE t0(k TEXT PRIMARY KEY,p TEXT,happened TEXT);"
            "CREATE TABLE t1(k TEXT PRIMARY KEY,p TEXT);"
            "CREATE TABLE t2(l TEXT,r TEXT);"
        )
        connection.executemany(
            "INSERT INTO t0 VALUES (?,?,?)",
            [
                ("A-1", '["A-1","A-2"]', "2024-01-01T00:00:00Z"),
                ("A-2", '["A-2"]', "2024-01-02T00:00:00Z"),
            ],
        )
        connection.executemany(
            "INSERT INTO t1 VALUES (?,?)",
            [
                ("B-1", '["B-1","B-2"]'),
                ("B-2", '["B-2"]'),
            ],
        )
        connection.executemany(
            "INSERT INTO t2 VALUES (?,?)",
            rows
            or [
                ("A-1", "B-1"),
                ("A-1", "B-2"),
                ("A-2", "B-2"),
            ],
        )
    manager = DatasetManager(tmp_path)
    schema = manager.inspect_schema_discovery("opaque")

    def object_mapping(name, table, json_reference):
        result = {
            "object_type": name,
            "source_table": table,
            "object_id_expression": f"{table}.p" if json_reference else f"{table}.k",
            "namespace_id": namespace,
        }
        if json_reference:
            result["reference_sources"] = [
                {
                    "source_table": table,
                    "json_column": "p",
                    "value_prefix": name + "-",
                    "evidence_references": [f"column:{table}.p"],
                }
            ]
        return result

    blueprint = ExtractionBlueprint.model_validate(
        {
            "target_process": "Observed source",
            "extraction_scope": "t0,t1,t2",
            "object_mappings": [
                object_mapping("A", "t0", json_source),
                object_mapping("B", "t1", json_target),
            ],
            "event_mappings": [
                {
                    "event_type": "Observation",
                    "activity_label": "Observation",
                    "source_table": "t0",
                    "event_id_expression": "t0.k",
                    "event_source_key_expression": "t0.k",
                    "timestamp_expression": "t0.happened",
                    "time_contract": {
                        "encoding": "iso8601",
                        "timezone": "UTC",
                        "justification": "Observed UTC suffix",
                    },
                }
            ],
            "event_to_object_mappings": [
                {
                    "event_type": "Observation",
                    "object_type": "A",
                    "object_id_expression": "t0.p" if json_source else "t0.k",
                    "qualifier": "primary",
                }
            ],
            "object_to_object_mappings": [
                {
                    "source_object_type": "A",
                    "target_object_type": "B",
                    "source_object_id_expression": "t2.l",
                    "target_object_id_expression": "t2.r",
                    "qualifier": "source_pair",
                    "relation_type": "source_pair",
                    "predicate_namespace_version": "domain:1.0",
                    "inverse_relation_type": "source_pair_inverse",
                    "canonical_direction": "forward",
                    "relation_description": (
                        "t2.l -> t2.r records an explicit source pair; "
                        "no business relationship or validity duration is established."
                    ),
                    "relation_source": {
                        "source_table": "t2",
                        "source_column": "l",
                        "target_column": "r",
                        "evidence_references": ["column:t2.l", "column:t2.r"],
                    },
                }
            ],
            "attribute_mappings": [],
            "join_paths": [],
            "filters": [],
            "assumptions": ["Source-pair meaning only."],
            "uncertainties": [],
        }
    )
    return manager, schema, path, blueprint


def execute(case):
    manager, schema, _, blueprint = case
    sql = SQLGenerationAgent().run(schema, blueprint)
    results = SQLExecutionTool(manager).execute_generated_sql("opaque", sql)
    assert all(result.success for result in results)
    issues = MaterializedDataValidator().validate(schema, blueprint, sql, results)
    return sql, results, issues


@pytest.mark.parametrize(
    "source_json,target_json",
    [(False, False), (True, False), (False, True), (True, True)],
)
@pytest.mark.parametrize("namespace", [False, True])
def test_scalar_pair_source_is_independent_of_identity_origin_and_namespacing(
    tmp_path, source_json, target_json, namespace
):
    case = setup(
        tmp_path, json_source=source_json, json_target=target_json, namespace=namespace
    )
    _, schema, path, blueprint = case
    before = path.read_bytes()
    contract_errors = [
        issue
        for issue in BlueprintConsistencyValidator().validate(schema, blueprint)
        if issue.blocking
    ]
    assert contract_errors == []
    restored = ExtractionBlueprint.from_json(blueprint.to_json())
    assert restored == blueprint
    sql, results, issues = execute(case)
    assert not [issue for issue in issues if issue.blocking]
    pair_sql = sql.extraction_plan.statements[3].sql
    assert "FROM t2" in pair_sql and "json_each" not in pair_sql
    relations = results[3].materialized_rows
    prefix_a, prefix_b = ("1:A:", "1:B:") if namespace else ("", "")
    assert {(r["object_id_1"], r["object_id_2"]) for r in relations} == {
        (prefix_a + "A-1", prefix_b + "B-1"),
        (prefix_a + "A-1", prefix_b + "B-2"),
        (prefix_a + "A-2", prefix_b + "B-2"),
    }
    assert {r["qualifier"] for r in relations} == {"source_pair"}
    tables = intermediate_tables_from_sql_execution_results(results)
    export = tmp_path / "export.sqlite"
    OCELExporter().export_ocel2_sqlite(tables, export)
    with sqlite3.connect(export) as connection:
        assert (
            connection.execute("SELECT COUNT(*) FROM object_object").fetchone()[0] == 3
        )
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "rows,code",
    [
        ([("A-999", "B-1")], "dangling_materialized_o2o_source"),
        ([("A-1", "B-999")], "dangling_materialized_o2o_target"),
    ],
)
def test_unknown_id_is_never_removed_by_membership_filter(tmp_path, rows, code):
    case = setup(tmp_path, json_target=True, namespace=True, rows=rows)
    _, results, issues = execute(case)
    assert results[3].row_count == 1
    assert any(issue.code == code and issue.blocking for issue in issues)
    with pytest.raises(OCEL2ExportError, match="unknown.*object ID"):
        OCELExporter().export_ocel2_sqlite(
            intermediate_tables_from_sql_execution_results(results),
            tmp_path / "bad.sqlite",
        )


def test_existing_id_of_wrong_type_does_not_prove_membership(tmp_path):
    case = setup(tmp_path, json_source=False, rows=[("B-1", "B-2")])
    _, _, issues = execute(case)
    assert any(
        issue.code == "explicit_o2o_endpoint_type_mismatch" and issue.blocking
        for issue in issues
    )


def test_null_relationship_is_absent_but_audited_and_other_family_is_counted(tmp_path):
    case = setup(
        tmp_path, rows=[("A-1", "B-1"), (None, "B-2"), ("A-2", None), ("X-9", "B-2")]
    )
    _, results, issues = execute(case)
    assert results[3].row_count == 1
    audit = results[3].diagnostics["row_accounting"][0]
    assert (
        audit["source_rows"],
        audit["selected_pair_rows"],
        audit["null_endpoint_rows"],
        audit["other_family_rows"],
    ) == (4, 1, 2, 1)
    assert any(
        issue.code == "null_explicit_o2o_endpoint_absent" and not issue.blocking
        for issue in issues
    )
    assert not [issue for issue in issues if issue.blocking]


@pytest.mark.parametrize("bad", ["", sqlite3.Binary(b"A-1")])
def test_empty_or_blob_endpoint_is_not_hidden_by_prefix_filter(tmp_path, bad):
    case = setup(tmp_path, namespace=True, rows=[(bad, "B-1")])
    _, _, issues = execute(case)
    assert any(
        issue.code == "invalid_explicit_o2o_source_id" and issue.blocking
        for issue in issues
    )


@pytest.mark.parametrize(
    "refs",
    [
        ["evidence-" + "f" * 24],
        ["column:t0.p", "column:t2.r"],
        ["column:t2.l"],
        ["table:t2"],
    ],
)
def test_fabricated_or_unscoped_or_one_sided_citation_rejected(tmp_path, refs):
    _, schema, _, blueprint = setup(tmp_path)
    blueprint.object_to_object_mappings[0].relation_source.evidence_references = refs
    with pytest.raises(ValueError, match="both endpoints"):
        SQLGenerationAgent().run(schema, blueprint)


@pytest.mark.parametrize(
    "field,value",
    [
        ("source_table", "t2;DELETE"),
        ("source_column", "json_each(p)"),
        ("target_column", "r || 'x'"),
    ],
)
def test_operator_fields_are_identifiers_not_sql(field, value):
    payload = {
        "source_table": "t2",
        "source_column": "l",
        "target_column": "r",
        "evidence_references": ["column:t2.l", "column:t2.r"],
    }
    payload[field] = value
    with pytest.raises(ValidationError):
        ExplicitRelationSource.model_validate(payload)


@pytest.mark.parametrize(
    "damage",
    [
        "expression",
        "missing_column",
        "missing_table",
        "join",
        "predicate",
        "description",
    ],
)
def test_malformed_recipe_fails_before_execution(tmp_path, damage):
    _, schema, _, blueprint = setup(tmp_path)
    mapping = blueprint.object_to_object_mappings[0]
    if damage == "expression":
        mapping.target_object_id_expression = "t2.r || 'invented'"
    elif damage == "missing_column":
        mapping.relation_source.target_column = "absent"
    elif damage == "missing_table":
        mapping.relation_source.source_table = "absent"
    elif damage == "join":
        mapping.join_path = "invented"
    elif damage == "predicate":
        mapping.inverse_relation_type = mapping.relation_type
    else:
        mapping.relation_description = None
    with pytest.raises(ValueError, match="Explicit O2O"):
        SQLGenerationAgent().run(schema, blueprint)


def test_ordinary_json_o2o_remains_unsupported(tmp_path):
    _, schema, _, blueprint = setup(tmp_path)
    blueprint.object_to_object_mappings[0].relation_source = None
    with pytest.raises(ValueError, match="co-occurrence"):
        SQLGenerationAgent().run(schema, blueprint)


def test_relation_source_does_not_change_other_materialization_queries(tmp_path):
    _, schema, _, blueprint = setup(tmp_path)
    without = copy.deepcopy(blueprint)
    without.object_to_object_mappings = []
    old = SQLGenerationAgent().run(schema, without)
    new = SQLGenerationAgent().run(schema, blueprint)
    assert [s.sql for i, s in enumerate(old.extraction_plan.statements) if i != 3] == [
        s.sql for i, s in enumerate(new.extraction_plan.statements) if i != 3
    ]


def test_object_id_affixes_are_not_guessed_from_relation_source(tmp_path):
    case = setup(tmp_path, json_source=False)
    blueprint = case[3]
    blueprint.object_mappings[0].object_id_expression = "'prefix:' || t0.k"
    _, results, issues = execute(case)
    assert results[3].row_count == 3
    assert any(
        issue.code == "dangling_materialized_o2o_source" and issue.blocking
        for issue in issues
    )


def test_equal_qualified_rows_keep_raw_lineage_without_losing_distinct_pairs(tmp_path):
    case = setup(tmp_path, rows=[("A-1", "B-1"), ("A-1", "B-1"), ("A-2", "B-2")])
    _, results, issues = execute(case)
    assert results[3].row_count == 3
    assert not [issue for issue in issues if issue.blocking]
    tables = intermediate_tables_from_sql_execution_results(results)
    assert len(tables.object_object_relations) == 2
    audit = tables.metadata["qualified_o2o_reconciliation"]
    assert audit["raw_row_count"] == 3 and audit["duplicate_source_row_count"] == 1
    occurrences = audit["duplicate_lineage"][0]["occurrences"]
    assert [item["row_index"] for item in occurrences] == [0, 1]
    assert [result.row_count for result in results] == [2, 4, 3, 3, 0, 0]


def acquire_pair_evidence(case, tmp_path, *, table="t2", columns=None):
    manager, schema, source, _ = case
    columns = columns or ["l", "r"]
    request = EvidenceRequest(
        request_id="pair-proof",
        need_id="pair-proof",
        run_id="pair-run",
        stage=EvidenceStage.AGENT_3,
        dataset_id="opaque",
        dataset_hash="sha256:" + hashlib.sha256(source.read_bytes()).hexdigest(),
        policy_version="1.0",
        probe_version="1.0",
        probe_type=EvidenceQuestionType.VALUE_DIVERSE_SAMPLE,
        tier=2,
        tables=[table],
        columns={table: columns},
        expected_result_shape=EvidenceResultShape.ROWS,
        access_scope=EvidenceAccessScope(run_id="pair-run"),
    )
    policy = EvidencePolicy(enabled=True)
    return EvidenceProbeService(
        datasets=manager,
        sandbox=EvidenceSQLSandbox([source.parent]),
        store=EvidenceStore(tmp_path / "cache"),
    ).execute(
        request,
        schema=schema,
        policy=policy,
        budget=EvidenceBudgetTracker(policy),
        run_directory=tmp_path / "run",
    )


@pytest.mark.parametrize("damage", [None, "cross_source", "out_of_scope"])
def test_acquired_pair_citations_remain_source_and_column_bound(tmp_path, damage):
    case = setup(tmp_path)
    _, schema, _, blueprint = case
    outcome = acquire_pair_evidence(
        case,
        tmp_path,
        table="t0" if damage == "out_of_scope" else "t2",
        columns=["k"] if damage == "out_of_scope" else ["l", "r"],
    )
    blueprint.object_to_object_mappings[0].relation_source.evidence_references = [
        outcome.summary.evidence_id
    ]
    if damage == "cross_source":
        schema.metadata[SOURCE_KEY]["dataset_hash"] = "sha256:" + "f" * 64
    if damage:
        with pytest.raises(ValueError, match="both endpoints"):
            SQLGenerationAgent().run(schema, blueprint)
    else:
        assert SQLGenerationAgent().run(schema, blueprint).extraction_plan


def test_qualified_mapping_model_keeps_operator_in_serialized_components(tmp_path):
    _, _, _, blueprint = setup(tmp_path)
    mapping = blueprint.object_to_object_mappings[0]
    restored = ObjectObjectMapping.model_validate(mapping.model_dump(mode="json"))
    assert restored.relation_source == mapping.relation_source
