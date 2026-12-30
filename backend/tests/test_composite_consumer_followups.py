"""Consumer compatibility for canonical tuple relation endpoints."""

from types import SimpleNamespace

import pytest
from test_relation_coverage_representation import relation_source_fixture

from app.domain.models import ColumnInfo, ExplicitRelationSource
from app.domain.source_identity import source_key_expression
from app.validation.o2o_endpoints import analyze_o2o_endpoints
from app.validation.semantic_coverage import source_coverage


@pytest.mark.parametrize("composite", [False, True])
@pytest.mark.parametrize("damaged_side", ["source", "target"])
def test_endpoint_analysis_keeps_valid_other_side_compatible(composite, damaged_side):
    schema, blueprint = relation_source_fixture()
    mapping = blueprint.object_to_object_mappings[0]
    mapping.relation_source = ExplicitRelationSource(
        source_table="links",
        source_column="source_id",
        target_column="target_id",
        evidence_references=["column:links.source_id", "column:links.target_id"],
    )
    if composite:
        mapping.relation_source = ExplicitRelationSource(
            source_table="links",
            source_columns=["scope", "source_id"],
            target_columns=["scope", "target_id"],
            evidence_references=[
                "column:links.scope",
                "column:links.source_id",
                "column:links.target_id",
            ],
        )
        mapping.source_object_id_expression = source_key_expression(
            "links", ["scope", "source_id"]
        )
        mapping.target_object_id_expression = source_key_expression(
            "links", ["scope", "target_id"]
        )
    setattr(mapping, damaged_side + "_object_id_expression", "links.wrong")
    analysis = analyze_o2o_endpoints(schema, mapping, *blueprint.object_mappings)
    assert analysis.source_expression_compatible is (damaged_side != "source")
    assert analysis.target_expression_compatible is (damaged_side != "target")


@pytest.mark.parametrize("as_dict", [False, True])
def test_coverage_accepts_complete_tuple_recipe_at_legacy_boundary(as_dict):
    schema, blueprint = relation_source_fixture()
    schema.get_table("links").columns.append(ColumnInfo(name="scope", data_type="TEXT"))
    mapping = blueprint.object_to_object_mappings[0]
    recipe = dict(
        source_table="links",
        source_columns=["scope", "source_id"],
        target_column="target_id",
        evidence_references=[
            "column:links.scope",
            "column:links.source_id",
            "column:links.target_id",
        ],
    )
    object.__setattr__(
        mapping, "relation_source", recipe if as_dict else SimpleNamespace(**recipe)
    )
    mapping.source_object_id_expression = source_key_expression(
        "links", ["scope", "source_id"]
    )
    report = source_coverage(schema, blueprint)
    relation = next(
        i for i in report["items"] if i.get("basis") == "typed_relation_source"
    )
    assert relation["source_columns"] == ["scope", "source_id"]
    assert relation["target_columns"] == ["target_id"]
    assert "links" in report["scope_tables"]
    mapping.source_object_id_expression = "links.scope || ':' || links.source_id"
    assert not any(
        i.get("basis") == "typed_relation_source"
        for i in source_coverage(schema, blueprint)["items"]
    )
