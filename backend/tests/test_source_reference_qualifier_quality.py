from pathlib import Path

import pytest
from pydantic import ValidationError

from app.domain.models import (
    EventMapping,
    EventObjectMapping,
    ExtractionBlueprint,
    ObjectMapping,
    ObjectObjectMapping,
    ProcessCandidate,
    ProcessSelection,
    RepairHistory,
)
from app.evidence.signatures import stable_signature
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


def test_literal_source_roles_remain_structural_without_semantic_credit(tmp_path: Path):
    roles = [
        ObjectObjectMapping(
            source_object_type="A",
            target_object_type="B",
            source_object_id_expression="a.id",
            target_object_id_expression="a.ref",
            qualifier=predicate,
            relation_type=predicate,
            inverse_relation_type=inverse,
            predicate_namespace_version=namespace,
            canonical_direction="forward",
            relation_description=(
                "Explicit source pair; meaning is not independently verified."
            ),
            semantic_basis=basis,
        )
        for predicate, inverse, namespace, basis in [
            ("literal_pair", "literal_pair_inverse", "domain:1.0", "source_reference"),
            ("member_of", "has_member", "1.0", None),
            ("authored_owner", "authored_owned", "domain:1.0", None),
            ("legacy", None, None, None),
        ]
    ]
    blueprint = ExtractionBlueprint(
        target_process="Scope",
        extraction_scope="Inspected test scope",
        object_mappings=[
            ObjectMapping(
                object_type=kind,
                source_table=kind.lower(),
                object_id_expression=kind.lower() + ".id",
            )
            for kind in ["A", "B"]
        ],
        event_mappings=[
            EventMapping(
                event_type="Observation",
                activity_label="Observation",
                source_table="a",
                event_id_expression="a.id",
                timestamp_expression="a.observed_at",
            )
        ],
        event_to_object_mappings=[
            EventObjectMapping(
                event_type="Observation",
                object_type="A",
                object_id_expression="a.id",
                qualifier="primary",
                qualifier_kind="object_role",
                role_key="primary",
                role_namespace_version="1.0",
            )
        ],
        object_to_object_mappings=roles,
        attribute_mappings=[],
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )
    selection = ProcessSelection(
        selected_process_name="Scope",
        selection_mode="automatic",
        justification="Test",
        selected_candidate=ProcessCandidate(
            name="Scope",
            description="Test",
            relevant_tables=["a", "b"],
            main_object_types=["A", "B"],
            possible_event_types=["Observation"],
            confidence=1.0,
        ),
    )
    tables = IntermediateTables(
        events=[
            IntermediateEvent(
                event_id="e1",
                activity="Observation",
                timestamp="2024-01-01T00:00:00Z",
                attributes={"event_type": "Observation"},
            )
        ],
        objects=[
            IntermediateObject(object_id=kind, object_type=kind) for kind in ["A", "B"]
        ],
        event_object_relations=[
            IntermediateEventObjectRelation(
                event_id="e1", object_id="A", qualifier="primary"
            )
        ],
        object_object_relations=[
            IntermediateObjectObjectRelation(
                object_id_1="A", object_id_2="B", qualifier=role.qualifier
            )
            for role in roles
        ],
        event_attributes=[],
        object_attributes=[],
    )
    log = OCELBuilder().build(tables)
    sqlite = OCELExporter().export_ocel2_sqlite(tables, tmp_path / "ocel2.sqlite")
    report = OCELQualityReporter().generate(
        ocel_log=log,
        intermediate_tables=tables,
        blueprint=blueprint,
        process_selection=selection,
        candidate_coverage_report=None,
        blueprint_coverage_report=None,
        candidate_repair_history=RepairHistory(),
        blueprint_repair_history=RepairHistory(),
        sqlite_path=sqlite,
    )
    assert report.counts.total_o2o == 4
    assert report.structural.qualifier_relation_count == 5
    # Typed E2O + compatible registered and authored domain predicates count;
    # the literal pair and legacy free-text qualifier do not.
    assert report.structural.qualifier_semantic_valid_count == 3
    assert report.structural.qualifier_coverage == 0.6
    assert report.structural.sqlite_import_contract_valid
    assert any(
        "Literal source references" in item
        for item in report.semantic_plausibility.limitations
    )
    assert len(log.object_object_relations) == 4


def test_optional_semantic_basis_preserves_legacy_payload_and_signature():
    old = ObjectObjectMapping(
        source_object_type="A",
        target_object_type="B",
        source_object_id_expression="a.id",
        target_object_id_expression="a.ref",
        qualifier="legacy",
    )
    payload = old.model_dump(mode="json")
    assert "semantic_basis" not in payload
    restored = ObjectObjectMapping.model_validate(payload)
    assert restored.semantic_basis is None
    assert restored.model_dump(mode="json") == payload
    explicit_null = ObjectObjectMapping.model_validate(
        payload | {"semantic_basis": None}
    )
    assert explicit_null.model_dump(mode="json") == payload
    assert stable_signature(restored.model_dump(mode="json")) == stable_signature(
        payload
    )
    restored.semantic_basis = "source_reference"
    annotated = restored.model_dump(mode="json")
    assert annotated["semantic_basis"] == "source_reference"
    assert ObjectObjectMapping.model_validate(annotated) == restored
    assert stable_signature(annotated) != stable_signature(payload)


def test_semantic_basis_does_not_allow_self_asserted_business_confirmation():
    with pytest.raises(ValidationError):
        ObjectObjectMapping(
            source_object_type="A",
            target_object_type="B",
            source_object_id_expression="a.id",
            target_object_id_expression="a.ref",
            qualifier="source_pair",
            semantic_basis="business_confirmed",
        )
