from app.domain.models import (
    ColumnInfo,
    ExtractionBlueprint,
    ObjectObjectMapping,
    SchemaContext,
    TableInfo,
)
from app.evidence.models import EvidenceStage
from app.validation.coverage_evidence import coverage_evidence_needs
from app.validation.o2o_inventory_state import current_o2o_candidate_inventory
from app.validation.semantic_coverage import coverage_issues, source_coverage


def fixture():
    schema = SchemaContext(
        tables=[
            TableInfo(
                name="x",
                row_count=2,
                columns=[ColumnInfo(name=n, data_type="TEXT") for n in ("a", "b")],
                sample_rows=[{"a": "A-1", "b": "B-1"}, {"a": "A-2", "b": "B-2"}],
            )
        ]
    )
    blueprint = ExtractionBlueprint(
        target_process="Observed",
        extraction_scope="x",
        object_mappings=[
            dict(object_type="A", source_table="x", object_id_expression="x.a"),
            dict(object_type="B", source_table="x", object_id_expression="x.b"),
        ],
        event_mappings=[],
        event_to_object_mappings=[],
        object_to_object_mappings=[],
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )
    return schema, blueprint


def test_missing_bridge_relation_is_not_hidden_by_zero_o2o_plan():
    schema, blueprint = fixture()
    report = source_coverage(schema, blueprint)
    relation = next(
        i for i in report["items"] if i.get("inventory_kind") == "scalar_pair"
    )
    assert relation["status"] == "unresolved"
    assert relation["representation"] == "unresolved"
    assert report["o2o_inventory_summary"]["candidate_total_count"] == 1
    issue = next(
        i for i in coverage_issues(report) if i.code == "semantic_relation_unaccounted"
    )
    need = coverage_evidence_needs(issue, schema, stage=EvidenceStage.AGENT_3)[0]
    assert need.columns == {"x": ["a", "b"]}
    assert need.question_type == "value_diverse_sample"
    assert need.decision_item_ids == [relation["item_id"]]


def test_reversed_explicit_pair_accounts_for_same_independent_candidate():
    schema, blueprint = fixture()
    blueprint.object_to_object_mappings = [
        ObjectObjectMapping(
            source_object_type="B",
            target_object_type="A",
            source_object_id_expression="x.b",
            target_object_id_expression="x.a",
            qualifier="literal_pair",
            semantic_basis="source_reference",
            relation_source=dict(
                source_table="x",
                source_column="b",
                target_column="a",
                evidence_references=["column:x.a", "column:x.b"],
            ),
        )
    ]
    report = source_coverage(schema, blueprint)
    relation = next(
        i for i in report["items"] if i.get("inventory_kind") == "scalar_pair"
    )
    assert relation["status"] == "mapped"
    assert relation["representation"] == "direct_o2o"
    assert report["semantic_correctness"] == "not_established_by_source_accounting"


def test_mapping_one_endpoint_as_object_does_not_claim_relation_coverage():
    schema, blueprint = fixture()
    blueprint.object_mappings = blueprint.object_mappings[:1]
    report = source_coverage(schema, blueprint)
    assert (
        next(i for i in report["items"] if i.get("inventory_kind") == "scalar_pair")[
            "status"
        ]
        == "unresolved"
    )


def test_a_new_bounded_sample_does_not_erase_prior_relation_work():
    schema, _ = fixture()
    inventory = current_o2o_candidate_inventory(schema)
    schema.metadata["o2o_candidate_inventory"] = inventory
    schema.tables[0].sample_rows = [{"a": "A-9", "b": None}]
    refreshed = current_o2o_candidate_inventory(schema)
    assert len(refreshed["items"]) == 1
    assert refreshed["items"][0]["historical_source_observation"]
    assert refreshed["items"][0]["automatic_mapping_eligible"] is False
    assert refreshed["complete"] is False


def test_inventory_history_cannot_expand_the_selected_scope():
    schema, _ = fixture()
    schema.metadata["o2o_candidate_inventory"] = current_o2o_candidate_inventory(schema)
    refreshed = current_o2o_candidate_inventory(schema, scope_tables=[])
    assert refreshed["items"] == []
