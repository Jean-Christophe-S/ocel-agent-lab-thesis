"""A source recipe is counted once; local FKs remain visible and matchable."""

import pytest
from test_o2o_planning_review import _fixture

from app.domain.models import ColumnInfo, ForeignKeyInfo, ObjectObjectMapping
from app.validation.semantic_coverage import source_coverage


def _scalar_mapping(*, reverse=False, qualifier="literal_pair"):
    return ObjectObjectMapping(
        source_object_type="B" if reverse else "A",
        target_object_type="A" if reverse else "B",
        source_object_id_expression="edges.right_ref" if reverse else "edges.left_ref",
        target_object_id_expression="edges.left_ref" if reverse else "edges.right_ref",
        qualifier=qualifier,
        relation_type=qualifier,
        predicate_namespace_version="domain:1.0",
        semantic_basis="source_reference",
        inverse_relation_type=qualifier + "_inverse",
        canonical_direction="forward",
        relation_description="Source-field pair; business meaning unverified.",
        relation_source={
            "source_table": "edges",
            "source_column": "right_ref" if reverse else "left_ref",
            "target_column": "left_ref" if reverse else "right_ref",
            "evidence_references": ["column:edges.left_ref", "column:edges.right_ref"],
        },
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_one_scalar_recipe_has_one_coverage_item_with_authored_provenance(reverse):
    schema, blueprint, selection = _fixture()
    blueprint.object_to_object_mappings = [_scalar_mapping(reverse=reverse)]
    report = source_coverage(schema, blueprint, selection)
    relations = [i for i in report["items"] if i["kind"] == "relation"]
    assert len(relations) == 1
    item = relations[0]
    assert item["inventory_kind"] == "scalar_pair"
    assert item["status"] == "mapped"
    assert item["item_id"].startswith("relation:o2o_inventory:")
    assert len(item["authored_relation_source_provenance"]) == 1
    assert item["authored_relation_source_provenance"][0]["source_object_type"] == (
        "B" if reverse else "A"
    )
    assert report["relation_representation_counts"] == {"direct_o2o": 1}
    assert report["semantic_correctness"] == "not_established_by_source_accounting"


def test_qualified_mappings_preserve_provenance_without_inflating_recipe_count():
    schema, blueprint, selection = _fixture()
    blueprint.object_to_object_mappings = [
        _scalar_mapping(qualifier="literal_a"),
        _scalar_mapping(qualifier="literal_b"),
    ]
    report = source_coverage(schema, blueprint, selection)
    relations = [i for i in report["items"] if i["kind"] == "relation"]
    assert len(relations) == 1
    assert {
        p["qualifier"] for p in relations[0]["authored_relation_source_provenance"]
    } == {"literal_a", "literal_b"}
    assert len(blueprint.object_to_object_mappings) == 2


def test_authored_scalar_without_sample_inventory_keeps_an_operator_coverage_item():
    schema, blueprint, selection = _fixture()
    schema.get_table("edges").sample_rows = []
    blueprint.object_to_object_mappings = [_scalar_mapping()]
    report = source_coverage(schema, blueprint, selection)
    relations = [i for i in report["items"] if i["kind"] == "relation"]
    assert len(relations) == 1
    assert relations[0]["basis"] == "typed_relation_source"
    assert relations[0]["status"] == "mapped"


@pytest.mark.parametrize("global_copy", [False, True])
def test_local_fk_accounted_and_global_duplicate_not_counted(global_copy):
    schema, blueprint, selection = _fixture()
    a = schema.get_table("a")
    a.columns.append(ColumnInfo(name="b_ref", data_type="TEXT"))
    for index, row in enumerate(a.sample_rows, 1):
        row["b_ref"] = f"B-{index}"
    relation = ForeignKeyInfo(
        source_table="a",
        source_columns=["b_ref"],
        target_table="b",
        target_columns=["k"],
    )
    a.foreign_keys = [relation]
    schema.foreign_keys = [relation] if global_copy else []
    blueprint.object_to_object_mappings = [
        ObjectObjectMapping(
            source_object_type="A",
            target_object_type="B",
            source_object_id_expression="a.k",
            target_object_id_expression="a.b_ref",
            qualifier="member_of",
            relation_type="member_of",
            inverse_relation_type="has_member",
            predicate_namespace_version="1.0",
            canonical_direction="forward",
        )
    ]
    report = source_coverage(schema, blueprint, selection)
    items = [i for i in report["items"] if i["item_id"] == "relation:a.b_ref->b.k"]
    assert len(items) == 1
    assert items[0]["status"] == "mapped"
    assert items[0]["representation"] == "direct_o2o"
    assert items[0]["basis"] == "declared"
