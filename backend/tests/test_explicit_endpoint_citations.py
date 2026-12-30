"""Only exact source-bound schema keys supplement scalar endpoint citations."""

import sqlite3

import pytest
from test_explicit_o2o_source import setup

from app.agents.sql_generation import SQLGenerationAgent
from app.domain.models import ProcessCandidate, ProcessSelection
from app.validation.explicit_endpoint_citations import inspected_pair_source_key_ids
from app.validation.explicit_o2o import (
    validate_explicit_relation_scope,
    validate_explicit_relation_source,
)
from app.validation.materialized_data import MaterializedDataValidator
from app.validation.sql_execution import SQLExecutionTool

KEY = "source-key:t2:l+r+k"


def _fixture(tmp_path):
    manager, _, source, blueprint = setup(tmp_path, json_source=False)
    with sqlite3.connect(source) as connection:
        connection.executescript(
            "ALTER TABLE t2 RENAME TO old_pair;"
            "CREATE TABLE t2(l TEXT,r TEXT,k TEXT,PRIMARY KEY(l,r,k));"
            "INSERT INTO t2 SELECT l,r,'kind' FROM old_pair;"
            "DROP TABLE old_pair;"
            "CREATE TABLE other(l TEXT,r TEXT,k TEXT,PRIMARY KEY(l,r,k));"
        )
    schema = manager.inspect_schema_discovery("opaque")
    selection = ProcessSelection(
        selected_process_name=blueprint.target_process,
        selection_mode="automatic",
        justification="Synthetic exact source selection",
        selected_candidate=ProcessCandidate(
            name=blueprint.target_process,
            description="Opaque source identities",
            relevant_tables=["t0", "t1", "t2"],
            main_object_types=["A", "B"],
            possible_event_types=["Observation"],
            confidence=1.0,
        ),
    )
    return manager, schema, source, blueprint, selection


def _with_citations(blueprint, citations):
    mapping = blueprint.object_to_object_mappings[0]
    source = mapping.relation_source.model_copy(
        update={"evidence_references": citations}
    )
    mapping = mapping.model_copy(update={"relation_source": source})
    return blueprint.model_copy(update={"object_to_object_mappings": [mapping]})


@pytest.mark.parametrize("citations", [[KEY], ["column:t2.l", "column:t2.r", KEY]])
def test_exact_composite_key_citation_validates_without_rewriting_pair(
    tmp_path, citations
):
    manager, schema, _, blueprint, selection = _fixture(tmp_path)
    original = blueprint
    canonical_sql = SQLGenerationAgent().run(schema, original)
    blueprint = _with_citations(blueprint, citations)
    before = blueprint.model_dump_json()
    validate_explicit_relation_source(schema, blueprint.object_to_object_mappings[0])
    validate_explicit_relation_scope(blueprint, selection)
    sql = SQLGenerationAgent().run(schema, blueprint)
    assert sql.generated_sql_statements == canonical_sql.generated_sql_statements
    execution = SQLExecutionTool(manager).execute_generated_sql("opaque", sql)
    assert all(result.success for result in execution)
    issues = MaterializedDataValidator().validate(
        schema, blueprint, sql, execution, selection
    )
    assert not any(issue.blocking for issue in issues)
    relations = next(
        r.materialized_rows
        for r in execution
        if r.intermediate_table_name == "object_object_relations"
    )
    assert {(r["object_id_1"], r["object_id_2"]) for r in relations} == {
        ("A-1", "B-1"),
        ("A-1", "B-2"),
        ("A-2", "B-2"),
    }
    assert blueprint.model_dump_json() == before


@pytest.mark.parametrize(
    "citation",
    [
        "source-key:t2:r+l+k",
        "source-key:t2:l+r",
        "source-key:t2:l+r+k+absent",
        "source-key:other:l+r+k",
        "source-key:missing:l+r+k",
        "source-key:t2:l",
        "source-key:t2:l + r + k",
        "source-key:t2:L+r+k",
        "evidence-invented",
        "column:other.l",
        "column:t2.absent",
    ],
)
def test_unknown_reordered_unrelated_and_partial_key_citations_remain_blocking(
    tmp_path, citation
):
    _, schema, _, blueprint, _ = _fixture(tmp_path)
    blueprint = _with_citations(blueprint, ["column:t2.l", "column:t2.r", citation])
    before = blueprint.model_dump_json()
    with pytest.raises(ValueError, match="unavailable or unrelated"):
        validate_explicit_relation_source(
            schema, blueprint.object_to_object_mappings[0]
        )
    assert blueprint.model_dump_json() == before


def test_empty_endpoint_evidence_fails_schema_validation(tmp_path):
    from pydantic import ValidationError

    _, schema, _, blueprint, _ = _fixture(tmp_path)
    blueprint = _with_citations(blueprint, [])
    with pytest.raises(ValidationError) as caught:
        validate_explicit_relation_source(
            schema, blueprint.object_to_object_mappings[0]
        )
    error, = caught.value.errors()
    assert error["loc"] == ("evidence_references",)
    assert error["type"] == "too_short"


@pytest.mark.parametrize("citations", [["column:t2.l"], ["table:t2"]])
def test_actual_missing_endpoint_evidence_is_not_filled_implicitly(tmp_path, citations):
    _, schema, _, blueprint, _ = _fixture(tmp_path)
    blueprint = _with_citations(blueprint, citations)
    with pytest.raises(ValueError, match="both endpoints"):
        validate_explicit_relation_source(
            schema, blueprint.object_to_object_mappings[0]
        )


def test_current_schema_and_not_metadata_aliases_define_source_key_authority(tmp_path):
    _, schema, _, blueprint, _ = _fixture(tmp_path)
    schema.metadata["available_summary_ids"] = ["source-key:t2:r+l+k"]
    schema.metadata["source_keys"] = [{"evidence_id": "source-key:t2:r+l+k"}]
    assert inspected_pair_source_key_ids(schema, "t2", "l", "r") == {KEY}
    schema.get_table("t2").primary_key = ["l", "k"]
    for column in schema.get_table("t2").columns:
        column.is_primary_key = column.name in {"l", "k"}
    assert not inspected_pair_source_key_ids(schema, "t2", "l", "r")
    blueprint = _with_citations(blueprint, [KEY])
    with pytest.raises(ValueError, match="unavailable or unrelated"):
        validate_explicit_relation_source(
            schema, blueprint.object_to_object_mappings[0]
        )


@pytest.mark.parametrize("problem", ["scope", "expression", "blob", "path"])
def test_exact_key_does_not_bypass_other_source_contract_gates(tmp_path, problem):
    _, schema, _, blueprint, selection = _fixture(tmp_path)
    blueprint = _with_citations(blueprint, [KEY])
    mapping = blueprint.object_to_object_mappings[0]
    if problem == "scope":
        selection.selected_candidate.relevant_tables = ["t0", "t1"]
        with pytest.raises(ValueError, match="outside"):
            validate_explicit_relation_scope(blueprint, selection)
    else:
        if problem == "expression":
            mapping = mapping.model_copy(update={"source_object_id_expression": "t2.r"})
        elif problem == "blob":
            schema.get_table("t2").columns[0].data_type = "BLOB"
        else:
            mapping = mapping.model_copy(update={"join_path": "invented"})
        with pytest.raises(ValueError):
            validate_explicit_relation_source(schema, mapping)


def test_key_acceptance_does_not_hide_full_source_orphans(tmp_path):
    manager, schema, source, blueprint, selection = _fixture(tmp_path)
    blueprint = _with_citations(blueprint, [KEY])
    with sqlite3.connect(source) as connection:
        connection.execute("INSERT INTO t2 VALUES ('A-999','B-1','kind')")
    validate_explicit_relation_source(schema, blueprint.object_to_object_mappings[0])
    sql = SQLGenerationAgent().run(schema, blueprint)
    execution = SQLExecutionTool(manager).execute_generated_sql("opaque", sql)
    assert all(r.success for r in execution)
    assert any(
        i.blocking
        for i in MaterializedDataValidator().validate(
            schema, blueprint, sql, execution, selection
        )
    )


def test_sensitive_key_fields_do_not_gain_new_citation_authority(tmp_path):
    _, schema, _, _, _ = _fixture(tmp_path)
    table = schema.get_table("t2")
    table.columns[0].name = "secret_id"
    table.primary_key = ["secret_id", "r", "k"]
    assert not inspected_pair_source_key_ids(schema, "t2", "secret_id", "r")


def test_exact_same_table_key_is_context_not_proof_for_other_endpoint_columns(tmp_path):
    _, schema, _, blueprint, _ = _fixture(tmp_path)
    table = schema.get_table("t2")
    table.primary_key = ["k"]
    for column in table.columns:
        column.is_primary_key = column.name == "k"
    key = "source-key:t2:k"
    with_context = _with_citations(blueprint, ["column:t2.l", "column:t2.r", key])
    validate_explicit_relation_source(schema, with_context.object_to_object_mappings[0])
    assert not inspected_pair_source_key_ids(schema, "t2", "l", "r")
    for citations in [[key], ["column:t2.l", key]]:
        missing_endpoint = _with_citations(blueprint, citations)
        with pytest.raises(ValueError, match="both endpoints"):
            validate_explicit_relation_source(
                schema, missing_endpoint.object_to_object_mappings[0]
            )


def test_partial_inspected_key_plus_other_endpoint_column_is_scoped_proof(tmp_path):
    _, schema, _, blueprint, _ = _fixture(tmp_path)
    table = schema.get_table("t2")
    table.primary_key = ["l", "k"]
    for column in table.columns:
        column.is_primary_key = column.name in {"l", "k"}
    key = "source-key:t2:l+k"
    accepted = _with_citations(blueprint, [key, "column:t2.r"])
    validate_explicit_relation_source(schema, accepted.object_to_object_mappings[0])
    missing = _with_citations(blueprint, [key])
    with pytest.raises(ValueError, match="both endpoints"):
        validate_explicit_relation_source(schema, missing.object_to_object_mappings[0])


def test_non_scalar_key_member_does_not_receive_new_source_key_authority(tmp_path):
    _, schema, _, _, _ = _fixture(tmp_path)
    from app.validation.explicit_endpoint_citations import inspected_source_key_columns

    schema.get_table("t2").columns[2].data_type = "BLOB"
    assert not inspected_source_key_columns(schema, "t2")


def _json_fixture(tmp_path):
    from test_json_o2o_source import _case

    manager, schema, blueprint, source = _case(
        tmp_path, [["A-1", "B-1"], ["A-2", "B-2"]]
    )
    mapping = blueprint.object_to_object_mappings[0]
    recipe = mapping.json_relation_source.model_copy(
        update={"evidence_references": ["column:x.p", "json:x:p"]}
    )
    blueprint = blueprint.model_copy(
        update={
            "object_to_object_mappings": [
                mapping.model_copy(update={"json_relation_source": recipe})
            ]
        }
    )
    return manager, schema, blueprint, source


def test_canonical_inspected_json_profile_citation_preserves_neutral_pair_sql(tmp_path):
    from app.validation.json_o2o import validate_json_relation_source

    manager, schema, blueprint, source = _json_fixture(tmp_path)
    before = blueprint.model_dump_json()
    source_bytes = source.read_bytes()
    validate_json_relation_source(schema, blueprint.object_to_object_mappings[0])
    sql = SQLGenerationAgent().run(schema, blueprint)
    execution = SQLExecutionTool(manager).execute_generated_sql("case", sql)
    assert all(r.success for r in execution)
    assert not any(
        i.blocking
        for i in MaterializedDataValidator().validate(schema, blueprint, sql, execution)
    )
    relations = next(
        r.materialized_rows
        for r in execution
        if r.intermediate_table_name == "object_object_relations"
    )
    assert {(r["object_id_1"], r["object_id_2"]) for r in relations} == {
        ("A-1", "B-1"),
        ("A-2", "B-2"),
    }
    assert blueprint.model_dump_json() == before and source.read_bytes() == source_bytes


@pytest.mark.parametrize(
    "problem",
    [
        "missing_profile",
        "unknown_profile_id",
        "wrong_column",
        "failed_profile",
        "unobserved_path",
        "certificate_only",
        "bool_sample_count",
        "no_valid_samples",
        "malformed_profile_list",
        "invented_probe",
        "unknown_canonical_id",
        "wrong_table_id",
        "dot_alias",
        "sensitive_path",
    ],
)
def test_unavailable_fake_or_unscoped_json_profile_ids_remain_rejected(
    tmp_path, problem
):
    from app.validation.json_o2o import validate_json_relation_source

    _, schema, blueprint, _ = _json_fixture(tmp_path)
    table = schema.get_table("x")
    profile = table.metadata["json_structure_profiles"][0]
    mapping = blueprint.object_to_object_mappings[0]
    source = mapping.json_relation_source
    if problem == "missing_profile":
        table.metadata["json_structure_profiles"] = []
    elif problem == "unknown_profile_id":
        profile["evidence_id"] = "evidence-fake"
    elif problem == "wrong_column":
        profile["column"] = "unseen"
    elif problem == "failed_profile":
        profile["status"] = "budget_exhausted_or_query_failed"
    elif problem == "unobserved_path":
        source = source.model_copy(update={"array_path": "$.nested"})
    elif problem == "certificate_only":
        table.metadata["json_structure_profiles"] = [
            {
                "column": "p",
                "evidence_id": "json:x:p",
                "complete": True,
                "single_endpoint_per_family_verified": True,
                "passed": True,
            }
        ]
    elif problem == "bool_sample_count":
        profile["valid_samples"] = True
    elif problem == "no_valid_samples":
        profile["valid_samples"] = 0
    elif problem == "malformed_profile_list":
        table.metadata["json_structure_profiles"] = None
    elif problem == "sensitive_path":
        source = source.model_copy(update={"array_path": "$.secrets"})
        profile["array_paths"] = ["$.secrets"]
    else:
        cite = {
            "invented_probe": "evidence-invented",
            "unknown_canonical_id": "json:x:absent",
            "wrong_table_id": "json:y:p",
            "dot_alias": "json:x.p",
        }[problem]
        source = source.model_copy(update={"evidence_references": ["column:x.p", cite]})
    mapping = mapping.model_copy(update={"json_relation_source": source})
    with pytest.raises(ValueError):
        validate_json_relation_source(schema, mapping)


def test_json_profile_citation_never_bypasses_neutral_semantic_contract(tmp_path):
    from app.validation.json_o2o import validate_json_relation_source

    _, schema, blueprint, _ = _json_fixture(tmp_path)
    mapping = blueprint.object_to_object_mappings[0].model_copy(
        update={"qualifier": "owns_permanently"}
    )
    with pytest.raises(ValueError, match="exact observed_co_reference"):
        validate_json_relation_source(schema, mapping)


def test_json_profile_citation_keeps_full_source_ambiguity_gate(tmp_path):
    manager, schema, blueprint, source = _json_fixture(tmp_path)
    with sqlite3.connect(source) as connection:
        connection.execute('UPDATE x SET p=\'["A-1","A-3","B-1"]\' WHERE k=\'0\'')
    sql = SQLGenerationAgent().run(schema, blueprint)
    execution = SQLExecutionTool(manager).execute_generated_sql("case", sql)
    issues = MaterializedDataValidator().validate(schema, blueprint, sql, execution)
    assert any(i.blocking for i in issues)
