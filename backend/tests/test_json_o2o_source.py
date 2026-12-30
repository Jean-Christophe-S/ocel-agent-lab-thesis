"""Same-row source co-reference never becomes an ambiguous Cartesian product."""

import json
import sqlite3

import pytest
from pydantic import ValidationError

from app.agents.sql_generation import SQLGenerationAgent
from app.datasets.manager import DatasetManager
from app.domain.models import (
    ExtractionBlueprint,
    JsonReferenceSource,
    JsonRelationSource,
    ProcessCandidate,
    ProcessSelection,
)
from app.validation.json_relation_contract import (
    JSON_COREFERENCE_DESCRIPTION,
    JSON_COREFERENCE_NAMESPACE,
    JSON_COREFERENCE_QUALIFIER,
)
from app.validation.materialized_data import MaterializedDataValidator
from app.validation.sql_execution import SQLExecutionTool
from app.validation.validators import BlueprintConsistencyValidator


def _case(tmp_path, payloads, *, namespace=False, scalar_target=False):
    folder = tmp_path / "case"
    folder.mkdir()
    (folder / "dataset.yaml").write_text(
        "id: case\nname: Case\ndescription: JSON pair test\ndatabase: source.sqlite\n"
    )
    path = folder / "source.sqlite"
    with sqlite3.connect(path) as c:
        c.executescript(
            "CREATE TABLE x(k TEXT PRIMARY KEY, p TEXT, at TEXT); "
            "CREATE TABLE y(k TEXT PRIMARY KEY);"
        )
        c.executemany(
            "INSERT INTO x VALUES(?,?,?)",
            [
                (
                    str(i),
                    value if isinstance(value, str) else json.dumps(value),
                    f"2026-01-0{i + 1}T00:00:00Z",
                )
                for i, value in enumerate(payloads)
            ],
        )
        c.execute("INSERT INTO y VALUES ('B-1')")
    manager = DatasetManager(tmp_path)
    schema = manager.inspect_schema_discovery("case")

    def object_mapping(name):
        if name == "B" and scalar_target:
            return {
                "object_type": name,
                "source_table": "y",
                "object_id_expression": "y.k",
                "namespace_id": namespace,
            }
        return {
            "object_type": name,
            "source_table": "x",
            "object_id_expression": "x.p",
            "namespace_id": namespace,
            "reference_sources": [
                {
                    "source_table": "x",
                    "json_column": "p",
                    "array_path": "$",
                    "value_prefix": name + "-",
                    "evidence_references": ["column:x.p"],
                }
            ],
        }

    blueprint = ExtractionBlueprint.model_validate(
        {
            "target_process": "Observed references",
            "extraction_scope": "x,y",
            "object_mappings": [object_mapping("A"), object_mapping("B")],
            "event_mappings": [
                {
                    "event_type": "Seen",
                    "source_table": "x",
                    "activity_label": "Seen",
                    "event_id_expression": "x.k",
                    "event_source_key_expression": "x.k",
                    "timestamp_expression": "x.at",
                    "time_contract": {
                        "encoding": "iso8601",
                        "timezone": "UTC",
                        "justification": "UTC suffix observed",
                    },
                }
            ],
            "event_to_object_mappings": [
                {
                    "event_type": "Seen",
                    "object_type": "A",
                    "object_id_expression": "x.p",
                    "qualifier": "observed",
                }
            ],
            "object_to_object_mappings": [
                {
                    "source_object_type": "A",
                    "target_object_type": "B",
                    "source_object_id_expression": "x.p",
                    "target_object_id_expression": "x.p",
                    "qualifier": JSON_COREFERENCE_QUALIFIER,
                    "relation_type": JSON_COREFERENCE_QUALIFIER,
                    "predicate_namespace_version": JSON_COREFERENCE_NAMESPACE,
                    "semantic_basis": "source_reference",
                    "relation_description": JSON_COREFERENCE_DESCRIPTION,
                    "json_relation_source": {
                        "source_table": "x",
                        "json_column": "p",
                        "array_path": "$",
                        "source_prefix": "A-",
                        "target_prefix": "B-",
                        "evidence_references": ["column:x.p"],
                    },
                }
            ],
            "attribute_mappings": [],
            "join_paths": [],
            "filters": [],
            "assumptions": ["Co-reference observation only."],
            "uncertainties": [],
        }
    )
    return manager, schema, blueprint, path


def _execute(case):
    manager, schema, blueprint, _ = case
    sql = SQLGenerationAgent().run(schema, blueprint)
    results = SQLExecutionTool(manager).execute_generated_sql("case", sql)
    assert all(r.success for r in results), [r.error_message for r in results]
    issues = MaterializedDataValidator().validate(schema, blueprint, sql, results)
    return sql, results, issues


@pytest.mark.parametrize("namespace", [False, True])
def test_same_row_pair_has_source_bound_membership_and_no_cross_row_pairs(
    tmp_path, namespace
):
    case = _case(
        tmp_path, [["A-1", "B-1"], ["A-2", "B-2"], ["A-3", "B-3"]], namespace=namespace
    )
    _, schema, blueprint, path = case
    source_bytes = path.read_bytes()
    assert not [
        i
        for i in BlueprintConsistencyValidator().validate(schema, blueprint)
        if i.blocking
    ]
    sql, results, issues = _execute(case)
    assert not [i for i in issues if i.blocking]
    prefix_a, prefix_b = ("1:A:", "1:B:") if namespace else ("", "")
    assert {
        (r["object_id_1"], r["object_id_2"]) for r in results[3].materialized_rows
    } == {
        (prefix_a + "A-1", prefix_b + "B-1"),
        (prefix_a + "A-2", prefix_b + "B-2"),
        (prefix_a + "A-3", prefix_b + "B-3"),
    }
    audit = results[3].diagnostics["row_accounting"][0]
    assert audit["selected_pair_rows"] == 3 and audit["ambiguous_endpoint_rows"] == 0
    assert audit["semantic_basis"] == "source_reference"
    assert path.read_bytes() == source_bytes
    assert ExtractionBlueprint.from_json(blueprint.to_json()) == blueprint
    assert (
        sql.extraction_plan.statements[3].row_audits[0]["origin"]
        == "json_same_row_o2o_source"
    )


def test_repeated_same_literal_is_one_endpoint_not_ambiguity(tmp_path):
    _, results, issues = _execute(_case(tmp_path, [["A-1", "A-1", "B-1"]]))
    assert len(results[3].materialized_rows) == 1
    assert not [i for i in issues if i.blocking]


@pytest.mark.parametrize(
    "payload",
    [
        ["A-1", "A-2", "B-1"],
        ["A-1", "B-1", "B-2"],
        ["A-1", "A-2", "B-1", "B-2"],
    ],
)
def test_ambiguous_family_is_blocked_instead_of_min_or_cartesian_pairing(
    tmp_path, payload
):
    _, results, issues = _execute(_case(tmp_path, [payload]))
    assert results[3].materialized_rows == []
    assert any(
        i.code == "ambiguous_or_invalid_json_o2o_source" and i.blocking for i in issues
    )
    assert results[3].diagnostics["row_accounting"][0]["ambiguous_endpoint_rows"] == 1


@pytest.mark.parametrize(
    "payload",
    [
        "{broken",
        {"source": "A-1", "target": "B-1"},
        ["A-1", "B-1", {"nested": "A-2"}],
        ["A-1", "B-1", 7],
    ],
)
def test_malformed_mixed_or_nested_source_is_not_silently_accepted(tmp_path, payload):
    _, _, issues = _execute(_case(tmp_path, [payload]))
    assert any(
        i.code == "ambiguous_or_invalid_json_o2o_source" and i.blocking for i in issues
    )


def test_absent_family_retains_accounting_and_does_not_create_object(tmp_path):
    _, results, issues = _execute(_case(tmp_path, [["A-1", "B-1"], ["A-2"]]))
    assert len(results[3].materialized_rows) == 1
    assert results[3].diagnostics["row_accounting"][0]["absent_endpoint_rows"] == 1
    assert not [i for i in issues if i.blocking]


def test_sparse_optional_pairs_audit_both_missing_sides_without_cross_row_pairing(
    tmp_path,
):
    case = _case(tmp_path, [["A-1", "B-1"], ["A-2"], ["B-2"], []])
    _, results, issues = _execute(case)
    assert not [i for i in issues if i.blocking]
    assert {
        (row["object_id_1"], row["object_id_2"])
        for row in results[3].materialized_rows
    } == {("A-1", "B-1")}
    audit = results[3].diagnostics["row_accounting"][0]
    assert audit["source_rows"] == 4
    assert audit["selected_pair_rows"] == 1
    assert audit["absent_endpoint_rows"] == 3
    assert audit["ambiguous_endpoint_rows"] == 0
    assert audit["missing_endpoint_policy"] == "skip_with_audit"


@pytest.mark.parametrize(
    "payload,scalar_target,expected_code",
    [
        (["A-3", "A-4", "B-1"], False, "ambiguous_or_invalid_json_o2o_source"),
        (["A-3", "B-99"], True, "dangling_materialized_o2o_target"),
    ],
)
def test_sparse_rows_do_not_hide_ambiguous_or_unmaterialized_endpoints(
    tmp_path, payload, scalar_target, expected_code
):
    _, results, issues = _execute(
        _case(tmp_path, [["A-1", "B-1"], ["A-2"], payload],
              scalar_target=scalar_target)
    )
    audit = results[3].diagnostics["row_accounting"][0]
    assert audit["absent_endpoint_rows"] == 1
    assert any(i.blocking and expected_code in i.code for i in issues)


def test_non_null_unknown_target_id_survives_pair_query_and_fails_membership(tmp_path):
    _, results, issues = _execute(
        _case(tmp_path, [["A-1", "B-99"]], scalar_target=True)
    )
    assert results[3].materialized_rows[0]["object_id_2"] == "B-99"
    assert any(i.blocking and "dangling" in i.code for i in issues)


@pytest.mark.parametrize(
    "changes",
    [
        {"semantic_basis": None},
        {"relation_type": "owns", "qualifier": "owns"},
        {"source_object_id_expression": "x.k"},
        {"join_path": "invented"},
    ],
)
def test_unverified_business_claim_or_arbitrary_recipe_rejected(tmp_path, changes):
    _, schema, blueprint, _ = _case(tmp_path, [["A-1", "B-1"]])
    blueprint.object_to_object_mappings[0] = blueprint.object_to_object_mappings[
        0
    ].model_copy(update=changes)
    with pytest.raises(ValueError, match="JSON O2O"):
        SQLGenerationAgent().run(schema, blueprint)


@pytest.mark.parametrize("left,right", [("A-", "A-"), ("A", "A-"), ("A-", "A")])
def test_family_prefix_overlap_is_a_model_error(left, right):
    with pytest.raises(ValidationError, match="disjoint"):
        JsonRelationSource(
            source_table="x",
            json_column="p",
            source_prefix=left,
            target_prefix=right,
            evidence_references=["column:x.p"],
        )


def test_unknown_evidence_and_outside_scope_fail_before_sql(tmp_path):
    _, schema, blueprint, _ = _case(tmp_path, [["A-1", "B-1"]])
    source = blueprint.object_to_object_mappings[0].json_relation_source
    source.evidence_references = ["probe:invented"]
    with pytest.raises(ValueError, match="inspected source-column"):
        SQLGenerationAgent().run(schema, blueprint)
    source.evidence_references = ["column:x.p"]
    selection = ProcessSelection(
        selected_process_name=blueprint.target_process,
        selection_mode="automatic",
        justification="Only y selected.",
        selected_candidate=ProcessCandidate(
            name=blueprint.target_process,
            description="Only y.",
            relevant_tables=["y"],
            main_object_types=["B"],
            possible_event_types=[],
            confidence=1,
        ),
    )
    issues = BlueprintConsistencyValidator().validate(schema, blueprint, selection)
    assert any(
        i.code == "explicit_o2o_source_outside_scope" and i.blocking for i in issues
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"qualifier": "observed_co_reference_owns_permanently"},
        {"relation_type": "observed_co_reference_owns_permanently"},
        {"inverse_relation_type": "owned_by"},
        {"canonical_direction": "inverse"},
        {"relation_description": "A owns B permanently."},
        {"predicate_namespace_version": "domain:1.0"},
    ],
)
def test_neutral_json_contract_is_blocking_and_repairable_without_silent_rewrite(
    tmp_path, changes
):
    _, schema, blueprint, _ = _case(tmp_path, [["A-1", "B-1"]])
    blueprint.object_to_object_mappings[0] = blueprint.object_to_object_mappings[
        0
    ].model_copy(update=changes)
    before = blueprint.to_json()
    issues = BlueprintConsistencyValidator().validate(schema, blueprint)
    issue = next(i for i in issues if i.code == "json_o2o_neutral_contract_invalid")
    assert issue.blocking
    assert "targeted_llm_patch" in issue.supported_repair_strategies
    assert issue.suggested_repair_target == "agent3_blueprint"
    with pytest.raises(ValueError, match="exact observed_co_reference contract"):
        SQLGenerationAgent().run(schema, blueprint)
    assert blueprint.to_json() == before


@pytest.mark.parametrize("optional", [False, True])
def test_nullable_neutral_contract_bypasses_only_business_predicate_checks(
    tmp_path, optional
):
    case = _case(tmp_path, [["A-1", "B-1"]])
    _, schema, blueprint, _ = case
    if optional:
        blueprint.object_to_object_mappings[0] = blueprint.object_to_object_mappings[
            0
        ].model_copy(
            update={
                "relation_type": None,
                "predicate_namespace_version": None,
                "relation_description": None,
            }
        )
    issues = BlueprintConsistencyValidator().validate(schema, blueprint)
    assert not [
        i
        for i in issues
        if i.blocking
        or i.code
        in {
            "o2o_predicate_legacy_untyped",
            "o2o_predicate_unknown",
            "o2o_domain_predicate_evidence_insufficient",
        }
    ]
    _, results, issues = _execute(case)
    assert not [i for i in issues if i.blocking]
    assert results[3].materialized_rows[0]["qualifier"] == JSON_COREFERENCE_QUALIFIER


@pytest.mark.parametrize("model", [JsonReferenceSource, JsonRelationSource])
@pytest.mark.parametrize(
    "path", ["$.secrets", "$.profile.access_token", "$.Credentials.refs"]
)
def test_both_typed_json_source_models_reject_nested_sensitive_paths(model, path):
    values = {
        "source_table": "x",
        "json_column": "p",
        "array_path": path,
        "evidence_references": ["column:x.p"],
    }
    if model is JsonRelationSource:
        values.update(source_prefix="A-", target_prefix="B-")
    with pytest.raises(ValidationError, match="Sensitive JSON paths"):
        model.model_validate(values)


@pytest.mark.parametrize("model", [JsonReferenceSource, JsonRelationSource])
def test_both_typed_json_source_models_limit_path_length(model):
    values = {
        "source_table": "x",
        "json_column": "p",
        "array_path": "$" + ".x" * 128,
        "evidence_references": ["column:x.p"],
    }
    if model is JsonRelationSource:
        values.update(source_prefix="A-", target_prefix="B-")
    with pytest.raises(ValidationError, match="256 characters"):
        model.model_validate(values)


@pytest.mark.parametrize("operator", ["object_reference", "json_relation"])
def test_saved_or_copied_sensitive_path_is_rechecked_before_sql(tmp_path, operator):
    _, schema, blueprint, _ = _case(tmp_path, [{"secrets": ["A-1", "B-1"]}])
    if operator == "object_reference":
        source = blueprint.object_mappings[0].reference_sources[0]
        blueprint.object_mappings[0].reference_sources[0] = source.model_copy(
            update={"array_path": "$.secrets"}
        )
    else:
        source = blueprint.object_to_object_mappings[0].json_relation_source
        blueprint.object_to_object_mappings[0].json_relation_source = source.model_copy(
            update={"array_path": "$.secrets"}
        )
    issues = BlueprintConsistencyValidator().validate(schema, blueprint)
    assert any(
        i.code == "json_reference_contract_invalid" and i.blocking for i in issues
    )
    with pytest.raises(ValueError, match="sensitive"):
        SQLGenerationAgent().run(schema, blueprint)
