"""Metadata-only normalization must not turn unsupported claims into facts."""

import pytest
from test_explicit_o2o_source import setup

from app.agents.sql_generation import SQLGenerationAgent
from app.domain.models import ObjectMapping, ProcessCandidate, ProcessSelection
from app.validation.explicit_o2o import validate_explicit_relation_source
from app.validation.materialized_data import MaterializedDataValidator
from app.validation.schema_evidence import build_schema_evidence_catalog
from app.validation.source_reference_metadata import (
    complete_authored_scalar_reference_metadata,
)
from app.validation.source_reference_o2o import apply_source_reference_o2o
from app.validation.sql_execution import SQLExecutionTool


def case(tmp_path, *, qualifier="l_to_r", direction=None):
    manager, schema, source, blueprint = setup(tmp_path, json_source=False)
    mapping = blueprint.object_to_object_mappings[0].model_copy(
        update={
            "qualifier": qualifier,
            "semantic_basis": "source_reference",
            "predicate_namespace_version": None,
            "relation_type": None,
            "inverse_relation_type": None,
            "canonical_direction": direction,
            "relation_description": None,
        }
    )
    blueprint = blueprint.model_copy(update={"object_to_object_mappings": [mapping]})
    selection = ProcessSelection(
        selected_process_name=blueprint.target_process,
        selection_mode="automatic",
        justification="Synthetic inspected source fields.",
        selected_candidate=ProcessCandidate(
            name=blueprint.target_process,
            description="Opaque identities.",
            relevant_tables=["t0", "t1", "t2"],
            main_object_types=["A", "B"],
            possible_event_types=["Observation"],
            confidence=1.0,
        ),
    )
    return manager, schema, source, blueprint, selection


@pytest.mark.parametrize("qualifier", ["l", "r", "l_to_r"])
@pytest.mark.parametrize("direction", [None, "unresolved"])
def test_exact_source_field_alternatives_compile_with_original_qualifiers(
    tmp_path, qualifier, direction
):
    manager, schema, _, blueprint, selection = case(
        tmp_path, qualifier=qualifier, direction=direction
    )
    before = blueprint.model_dump(mode="json")
    normalized, audit = complete_authored_scalar_reference_metadata(
        schema, blueprint, selection
    )
    assert blueprint.model_dump(mode="json") == before
    assert normalized.object_to_object_mappings[0].qualifier == qualifier
    assert audit["completed_this_pass_count"] == 1
    assert audit["queries"] == audit["provider_calls"] == 0
    validate_explicit_relation_source(schema, normalized.object_to_object_mappings[0])
    sql = SQLGenerationAgent().run(schema, normalized)
    execution = SQLExecutionTool(manager).execute_generated_sql("opaque", sql)
    assert all(result.success for result in execution)
    issues = MaterializedDataValidator().validate(
        schema, normalized, sql, execution, selection
    )
    assert not any(issue.blocking for issue in issues)
    relations = next(
        result.materialized_rows
        for result in execution
        if result.intermediate_table_name == "object_object_relations"
    )
    assert len(relations) == 3
    assert {(row["object_id_1"], row["object_id_2"]) for row in relations} == {
        ("A-1", "B-1"),
        ("A-1", "B-2"),
        ("A-2", "B-2"),
    }


@pytest.mark.parametrize(
    "updates",
    [
        {"qualifier": "owns_permanently"},
        {"predicate_namespace_version": "domain:1.0"},
        {"relation_type": "owns"},
        {"inverse_relation_type": "owned_by"},
        {"canonical_direction": "inverse"},
        {"canonical_direction": "forward"},
        {"relation_description": "A owns B permanently."},
        {"semantic_basis": None},
    ],
)
def test_semantic_claim_or_partial_metadata_is_not_silently_rewritten(
    tmp_path, updates
):
    _, schema, _, blueprint, selection = case(tmp_path)
    blueprint.object_to_object_mappings[0] = blueprint.object_to_object_mappings[
        0
    ].model_copy(update=updates)
    before = blueprint.model_dump(mode="json")
    result, audit = complete_authored_scalar_reference_metadata(
        schema, blueprint, selection
    )
    assert result.model_dump(mode="json") == before
    assert audit["completed_this_pass_count"] == 0
    with pytest.raises(ValueError):
        SQLGenerationAgent().run(schema, result)


@pytest.mark.parametrize(
    "problem",
    [
        "missing_citation",
        "unknown_citation",
        "expression",
        "column",
        "scope",
        "no_selection",
        "sensitive",
    ],
)
def test_invalid_source_authority_leaves_original_mapping_blocked(tmp_path, problem):
    _, schema, _, blueprint, selection = case(tmp_path)
    mapping = blueprint.object_to_object_mappings[0]
    source = mapping.relation_source
    if problem == "missing_citation":
        source = source.model_copy(update={"evidence_references": ["column:t2.l"]})
    elif problem == "unknown_citation":
        source = source.model_copy(
            update={
                "evidence_references": [
                    *source.evidence_references,
                    "evidence-unavailable",
                ]
            }
        )
    elif problem == "expression":
        mapping = mapping.model_copy(update={"source_object_id_expression": "t2.r"})
    elif problem == "column":
        source = source.model_copy(update={"target_column": "missing"})
        mapping = mapping.model_copy(
            update={"target_object_id_expression": "t2.missing", "qualifier": "l"}
        )
    elif problem == "scope":
        selection.selected_candidate.relevant_tables = ["t0", "t1"]
    elif problem == "no_selection":
        selection = None
    else:
        source = source.model_copy(update={"source_column": "secret_id"})
        mapping = mapping.model_copy(
            update={
                "source_object_id_expression": "t2.secret_id",
                "qualifier": "secret_id",
            }
        )
    blueprint.object_to_object_mappings[0] = mapping.model_copy(
        update={"relation_source": source}
    )
    before = blueprint.model_dump(mode="json")
    result, audit = complete_authored_scalar_reference_metadata(
        schema, blueprint, selection
    )
    assert result.model_dump(mode="json") == before
    assert audit["completed_this_pass_count"] == 0
    with pytest.raises(ValueError):
        SQLGenerationAgent().run(schema, result)


def test_idempotent_and_no_rare_objects_filters_or_citations_discarded(tmp_path):
    _, schema, _, blueprint, selection = case(tmp_path)
    blueprint.object_mappings.append(
        ObjectMapping(
            object_type="Rare",
            source_table="t1",
            object_id_expression="t1.k",
            namespace_id=True,
        )
    )
    blueprint.filters = ["t2.l IS NOT NULL"]
    before = blueprint.model_dump(mode="json")
    result, audit = complete_authored_scalar_reference_metadata(
        schema, blueprint, selection
    )
    second, repeated = complete_authored_scalar_reference_metadata(
        schema, result, selection
    )
    assert second.model_dump(mode="json") == result.model_dump(mode="json")
    assert repeated["completed_this_pass_count"] == 0
    assert audit["complete_endpoint_membership_verified"] is False
    for key, value in before.items():
        if key != "object_to_object_mappings":
            assert result.model_dump(mode="json")[key] == value
    old, new = (
        blueprint.object_to_object_mappings[0],
        result.object_to_object_mappings[0],
    )
    for key in [
        "source_object_type",
        "target_object_type",
        "source_object_id_expression",
        "target_object_id_expression",
        "qualifier",
        "relation_source",
    ]:
        assert getattr(new, key) == getattr(old, key)
    assert (
        "Business predicate and temporal persistence are unknown"
        in new.relation_description
    )


def test_existing_controller_hook_records_normalization_without_new_mapping(tmp_path):
    _, schema, _, blueprint, selection = case(tmp_path)
    normalized, audit = apply_source_reference_o2o(
        schema, blueprint, selection, build_schema_evidence_catalog(schema)
    )
    assert len(normalized.object_to_object_mappings) == 1
    assert audit["added_this_pass_count"] == 0
    assert audit["authored_metadata_completion"]["completed_this_pass_count"] == 1
    assert schema.metadata["source_reference_o2o_audit"] == audit
    assert normalized.object_mappings == blueprint.object_mappings
    repeated, repeated_audit = apply_source_reference_o2o(
        schema, normalized, selection, build_schema_evidence_catalog(schema)
    )
    assert repeated == normalized
    assert (
        repeated_audit["authored_metadata_completion"]["completed_this_pass_count"] == 0
    )
    assert (
        repeated_audit["authored_metadata_completion"]["completed_mapping_count"] == 1
    )
    assert (
        repeated_audit["authored_metadata_completion"]["completed_mapping_records"]
        == audit["authored_metadata_completion"]["completed_mapping_records"]
    )


def test_full_source_orphan_is_not_removed_to_make_normalization_pass(tmp_path):
    manager, schema, _, blueprint, selection = case(tmp_path)
    import sqlite3

    with sqlite3.connect(
        manager.resolve_source_path(manager.load_metadata("opaque"))
    ) as connection:
        connection.execute("INSERT INTO t2 VALUES ('A-1','B-absent')")
    normalized, _ = complete_authored_scalar_reference_metadata(
        schema, blueprint, selection
    )
    sql = SQLGenerationAgent().run(schema, normalized)
    execution = SQLExecutionTool(manager).execute_generated_sql("opaque", sql)
    relations = next(
        result.materialized_rows
        for result in execution
        if result.intermediate_table_name == "object_object_relations"
    )
    assert any(row["object_id_2"] == "B-absent" for row in relations)
    issues = MaterializedDataValidator().validate(
        schema, normalized, sql, execution, selection
    )
    assert any(issue.blocking for issue in issues)


def test_audit_distinguishes_endpoint_type_variations_and_prunes_removed_mapping(
    tmp_path,
):
    _, schema, _, blueprint, selection = case(tmp_path)
    blueprint.object_mappings.extend(
        [
            blueprint.object_mappings[0].model_copy(
                update={"object_type": "OtherA", "namespace_id": True}
            ),
            blueprint.object_mappings[1].model_copy(
                update={"object_type": "OtherB", "namespace_id": True}
            ),
        ]
    )
    blueprint.object_to_object_mappings.append(
        blueprint.object_to_object_mappings[0].model_copy(
            update={
                "source_object_type": "OtherA",
                "target_object_type": "OtherB",
            }
        )
    )
    catalog = build_schema_evidence_catalog(schema)
    completed, audit = apply_source_reference_o2o(schema, blueprint, selection, catalog)
    detail = audit["authored_metadata_completion"]
    assert detail["completed_this_pass_count"] == detail["completed_mapping_count"] == 2
    assert (
        len({mapping.relation_type for mapping in completed.object_to_object_mappings})
        == 1
    )
    repeated, repeated_audit = apply_source_reference_o2o(
        schema, completed, selection, catalog
    )
    assert repeated == completed
    assert (
        repeated_audit["authored_metadata_completion"]["completed_this_pass_count"] == 0
    )
    assert (
        repeated_audit["authored_metadata_completion"]["completed_mapping_count"] == 2
    )
    removed = repeated.model_copy(
        update={"object_to_object_mappings": [repeated.object_to_object_mappings[1]]}
    )
    _, pruned_audit = apply_source_reference_o2o(schema, removed, selection, catalog)
    retained = pruned_audit["authored_metadata_completion"]["completed_mapping_records"]
    assert pruned_audit["authored_metadata_completion"]["completed_mapping_count"] == 1
    assert retained[0]["source_object_type"] == "OtherA"
    assert retained[0]["target_object_type"] == "OtherB"
