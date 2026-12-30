"""Neutral JSON observations remain distinct from business qualifier accuracy."""

import sqlite3

import pytest

from app.domain.models import (
    ExtractionBlueprint,
    OCELStructuralQuality,
    ProcessCandidate,
    ProcessSelection,
    RepairHistory,
)
from app.ocel import (
    IntermediateEvent,
    IntermediateEventObjectRelation,
    IntermediateObject,
    IntermediateObjectObjectRelation,
    IntermediateTables,
    OCELBuilder,
    OCELExporter,
    OCELQualityReporter,
)
from app.ocel.quality import (
    _neutral_json_o2o_relation_count,
    _semantic_qualifier_count,
)
from app.validation.json_relation_contract import (
    JSON_COREFERENCE_NAMESPACE,
    JSON_COREFERENCE_QUALIFIER,
)


def _fixture():
    blueprint = ExtractionBlueprint.model_validate(
        {
            "target_process": "Observation",
            "extraction_scope": "x,y",
            "object_mappings": [
                {
                    "object_type": "A",
                    "source_table": "x",
                    "object_id_expression": "x.id",
                },
                {
                    "object_type": "B",
                    "source_table": "y",
                    "object_id_expression": "y.id",
                },
            ],
            "event_mappings": [
                {
                    "event_type": "Seen",
                    "activity_label": "Seen",
                    "source_table": "x",
                    "event_id_expression": "x.id",
                    "timestamp_expression": "x.at",
                }
            ],
            "event_to_object_mappings": [
                {
                    "event_type": "Seen",
                    "object_type": "A",
                    "object_id_expression": "x.id",
                    "qualifier": "primary",
                    "qualifier_kind": "object_role",
                    "role_key": "primary",
                    "role_namespace_version": "1.0",
                }
            ],
            "object_to_object_mappings": [
                {
                    "source_object_type": "A",
                    "target_object_type": "B",
                    "source_object_id_expression": "x.refs",
                    "target_object_id_expression": "x.refs",
                    "semantic_basis": "source_reference",
                    "qualifier": JSON_COREFERENCE_QUALIFIER,
                    "relation_type": JSON_COREFERENCE_QUALIFIER,
                    "predicate_namespace_version": JSON_COREFERENCE_NAMESPACE,
                    "json_relation_source": {
                        "source_table": "x",
                        "json_column": "refs",
                        "source_prefix": "A-",
                        "target_prefix": "B-",
                        "evidence_references": ["column:x.refs"],
                    },
                }
            ],
            "attribute_mappings": [],
            "join_paths": [],
            "filters": [],
            "assumptions": [],
            "uncertainties": [],
        }
    )
    tables = IntermediateTables(
        events=[
            IntermediateEvent(
                event_id="e1",
                activity="Seen",
                timestamp="2026-01-01T00:00:00Z",
                attributes={"event_type": "Seen"},
            )
        ],
        objects=[
            IntermediateObject(object_id="A-1", object_type="A"),
            IntermediateObject(object_id="B-1", object_type="B"),
        ],
        event_object_relations=[
            IntermediateEventObjectRelation(
                event_id="e1", object_id="A-1", qualifier="primary"
            )
        ],
        object_object_relations=[
            IntermediateObjectObjectRelation(
                object_id_1="A-1",
                object_id_2="B-1",
                qualifier=JSON_COREFERENCE_QUALIFIER,
            )
        ],
        event_attributes=[],
        object_attributes=[],
    )
    return blueprint, tables, OCELBuilder().build(tables)


def _count(blueprint, log, types=None):
    return _neutral_json_o2o_relation_count(
        blueprint=blueprint,
        ocel_log=log,
        object_type_by_id=types or {"A-1": "A", "B-1": "B"},
    )


@pytest.mark.parametrize("optional", [False, True])
def test_exact_neutral_json_observation_counts_without_business_credit(optional):
    blueprint, _, log = _fixture()
    if optional:
        blueprint.object_to_object_mappings[0] = blueprint.object_to_object_mappings[
            0
        ].model_copy(
            update={"relation_type": None, "predicate_namespace_version": None}
        )
    assert _count(blueprint, log) == 1
    # Only the typed E2O role earns business-semantic namespace coverage.
    assert (
        _semantic_qualifier_count(
            blueprint=blueprint,
            ocel_log=log,
            event_type_by_id={"e1": "Seen"},
            object_type_by_id={"A-1": "A", "B-1": "B"},
        )
        == 1
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"qualifier": "observed_co_reference_owns"},
        {"relation_type": "observed_co_reference_owns"},
        {"predicate_namespace_version": "domain:1.0"},
        {"inverse_relation_type": "owned_by"},
        {"canonical_direction": "forward"},
        {"relation_description": "A owns B."},
        {"semantic_basis": None},
        {"json_relation_source": None},
    ],
)
def test_malformed_contract_or_non_json_mapping_has_no_neutral_credit(changes):
    blueprint, _, log = _fixture()
    blueprint.object_to_object_mappings[0] = blueprint.object_to_object_mappings[
        0
    ].model_copy(update=changes)
    assert _count(blueprint, log) == 0


@pytest.mark.parametrize(
    "qualifier",
    [
        "observed-co-reference",
        "observed_co_reference ",
        "observed_co_reference_owns",
        None,
    ],
)
def test_serialized_qualifier_requires_exact_match(qualifier):
    blueprint, _, log = _fixture()
    log.object_object_relations[0].qualifier = qualifier
    assert _count(blueprint, log) == 0


@pytest.mark.parametrize(
    "types", [{"A-1": "B", "B-1": "A"}, {"A-1": "A"}, {"A-1": "A", "B-1": "Other"}]
)
def test_serialized_endpoint_type_pair_requires_exact_match(types):
    blueprint, _, log = _fixture()
    assert _count(blueprint, log, types) == 0


def test_empty_relations_and_legacy_quality_payload_default_to_zero():
    blueprint, _, log = _fixture()
    log.object_object_relations = []
    assert _count(blueprint, log) == 0
    structural = OCELStructuralQuality.model_validate(
        {
            "unique_event_ids": True,
            "unique_object_ids": True,
            "dangling_e2o_count": 0,
            "dangling_o2o_count": 0,
            "event_type_references_valid": True,
            "object_type_references_valid": True,
            "qualifier_coverage": 0,
            "sqlite_export_created": True,
            "sqlite_import_contract_valid": True,
        }
    )
    assert structural.neutral_json_o2o_relation_count == 0


def test_model_interpretation_is_not_counted_as_neutral_source_proof():
    from app.domain.models import SemanticInterpretation

    blueprint, _, log = _fixture()
    mapping = blueprint.object_to_object_mappings[0]
    blueprint.object_to_object_mappings[0] = mapping.model_copy(update={
        "semantic_basis": "model_inferred",
        "predicate_namespace_version": "domain:1.0",
        "inverse_relation_type": "co_reference_inverse",
        "canonical_direction": "forward",
        "semantic_interpretation": SemanticInterpretation(
            rationale="Same source row suggests a directed role.",
            evidence_references=["column:x.refs"], confidence="low",
            uncertainty="The direction is not verified.",
        ),
    })
    assert _count(blueprint, log) == 0


def test_report_and_export_preserve_limited_observation_without_namespace_promotion(
    tmp_path,
):
    blueprint, tables, log = _fixture()
    sqlite_path = OCELExporter().export_ocel2_sqlite(tables, tmp_path / "ocel2.sqlite")
    selection = ProcessSelection(
        selected_process_name="Observation",
        selection_mode="automatic",
        justification="Synthetic source scope",
        selected_candidate=ProcessCandidate(
            name="Observation",
            description="Synthetic scope",
            relevant_tables=["x", "y"],
            main_object_types=["A", "B"],
            possible_event_types=["Seen"],
            confidence=1,
        ),
    )
    report = OCELQualityReporter().generate(
        ocel_log=log,
        intermediate_tables=tables,
        blueprint=blueprint,
        process_selection=selection,
        candidate_coverage_report=None,
        blueprint_coverage_report=None,
        candidate_repair_history=RepairHistory(),
        blueprint_repair_history=RepairHistory(),
        sqlite_path=sqlite_path,
    )
    assert report.structural.qualifier_semantic_valid_count == 1
    assert report.structural.neutral_json_o2o_relation_count == 1
    assert report.structural.qualifier_relation_count == 2
    assert report.structural.qualifier_coverage == 0.5
    issue = next(i for i in report.issues if i.code == "qualifier_coverage_low")
    assert (
        "1 relations serialize neutral JSON co-reference observations" in issue.message
    )
    assert issue.observed["neutral_json_o2o_relation_count"] == 1
    assert report.semantic_plausibility.metrics["neutral_json_o2o_relation_count"] == 1
    assert any(
        "quality reporting alone does not verify source support" in s
        for s in report.semantic_plausibility.limitations
    )
    assert report.structural.sqlite_import_contract_valid
    with sqlite3.connect(sqlite_path) as db:
        assert db.execute("SELECT ocel_qualifier FROM object_object").fetchall() == [
            (JSON_COREFERENCE_QUALIFIER,)
        ]
        columns = {r[1] for r in db.execute("PRAGMA table_info(object_object)")}
        assert columns == {"ocel_source_id", "ocel_target_id", "ocel_qualifier"}
    # The standard SQLite core carries a qualifier, not the Blueprint namespace.
    assert JSON_COREFERENCE_NAMESPACE in blueprint.to_json()
