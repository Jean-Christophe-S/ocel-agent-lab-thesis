import pytest

from app.domain.models import (
    AttributeMapping,
    ColumnInfo,
    EventMapping,
    EventObjectMapping,
    ExtractionBlueprint,
    ObjectMapping,
    SchemaContext,
    TableInfo,
)
from app.validation import AttributeScopeValidator


def _schema() -> SchemaContext:
    columns = [
        ColumnInfo(name="entity_id", data_type="INTEGER", is_primary_key=True),
        ColumnInfo(name="occurred_at", data_type="TIMESTAMP"),
        *[
            ColumnInfo(name=name, data_type="TEXT")
            for name in (
                "amount",
                "currency",
                "channel",
                "product",
                "quantity",
                "unit_price",
                "method",
                "carrier",
                "confirmed_by",
                "issued_by",
                "dispatch_warehouse",
                "received_via",
                "status",
            )
        ],
    ]
    return SchemaContext(
        tables=[
            TableInfo(
                name="entities",
                columns=columns,
                primary_key=["entity_id"],
            )
        ]
    )


def _blueprint(attributes: list[AttributeMapping]) -> ExtractionBlueprint:
    return ExtractionBlueprint(
        target_process="Neutral lifecycle",
        extraction_scope="Synthetic neutral attribute scope.",
        object_mappings=[
            ObjectMapping(
                object_type="Entity",
                source_table="entities",
                object_id_expression="entities.entity_id",
            )
        ],
        event_mappings=[
            EventMapping(
                event_type="Action Completed",
                activity_label="Action Completed",
                source_table="entities",
                event_id_expression=(
                    "'action-completed-' || CAST(entities.entity_id AS TEXT)"
                ),
                timestamp_expression="entities.occurred_at",
                event_source_key_expression="entities.entity_id",
            )
        ],
        event_to_object_mappings=[
            EventObjectMapping(
                event_type="Action Completed",
                object_type="Entity",
                object_id_expression="entities.entity_id",
                qualifier="Primary entity for the action.",
                qualifier_kind="object_role",
                role_namespace_version="1.0",
                role_key="primary",
            )
        ],
        object_to_object_mappings=[],
        attribute_mappings=attributes,
        join_paths=[],
        filters=[],
        assumptions=[],
        uncertainties=[],
    )


@pytest.mark.parametrize(
    "attribute_name",
    [
        "amount",
        "currency",
        "channel",
        "product",
        "quantity",
        "unit_price",
        "method",
        "carrier",
    ],
)
def test_persistent_entity_patterns_warn_when_mapped_to_event(
    attribute_name: str,
) -> None:
    mapping = AttributeMapping(
        target_scope="event",
        target_type="Action Completed",
        attribute_name=attribute_name,
        source_expression=f"entities.{attribute_name}",
    )

    issues = AttributeScopeValidator().validate(
        _schema(),
        _blueprint([mapping]),
    )
    issue = next(item for item in issues if item.code == "attribute_scope_suspicious")

    assert issue.expected["target_scope"] == "object"
    assert issue.blocking is False


@pytest.mark.parametrize(
    "attribute_name,expected_role",
    [
        ("confirmed_by", "actor"),
        ("issued_by", "actor"),
        ("dispatch_warehouse", "location"),
        ("received_via", "channel"),
    ],
)
def test_operation_execution_patterns_warn_when_mapped_to_object(
    attribute_name: str,
    expected_role: str,
) -> None:
    mapping = AttributeMapping(
        target_scope="object",
        target_type="Entity",
        attribute_name=attribute_name,
        source_expression=f"entities.{attribute_name}",
    )

    issues = AttributeScopeValidator().validate(
        _schema(),
        _blueprint([mapping]),
    )
    issue = next(item for item in issues if item.code == "attribute_scope_suspicious")

    assert issue.expected["target_scope"] == "event"
    assert issue.expected["semantic_role"] == expected_role


def test_explicit_well_grounded_attribute_metadata_is_issue_free() -> None:
    attributes = [
        AttributeMapping(
            target_scope="object",
            target_type="Entity",
            attribute_name="amount",
            source_expression="entities.amount",
            semantic_role="measure",
            temporal_behavior="stable",
            scope_rationale="Amount is a persistent property of the entity row.",
            evidence_references=["schema:entities.amount"],
        ),
        AttributeMapping(
            target_scope="event",
            target_type="Action Completed",
            attribute_name="confirmed_by",
            source_expression="entities.confirmed_by",
            semantic_role="actor",
            temporal_behavior="event_specific",
            scope_rationale="The actor performed this concrete confirmation.",
            evidence_references=["schema:entities.confirmed_by"],
        ),
    ]

    issues = AttributeScopeValidator().validate(_schema(), _blueprint(attributes))

    assert issues == []


def test_time_varying_state_is_not_silently_treated_as_stable() -> None:
    mapping = AttributeMapping(
        target_scope="object",
        target_type="Entity",
        attribute_name="status",
        source_expression="entities.status",
        semantic_role="state",
        temporal_behavior="stable",
        scope_rationale="Current entity status.",
    )

    issues = AttributeScopeValidator().validate(
        _schema(),
        _blueprint([mapping]),
    )
    issue = next(item for item in issues if item.code == "attribute_scope_suspicious")

    assert issue.expected["temporal_behavior"] == "time_varying"


def test_legacy_attribute_metadata_is_optional_but_warned() -> None:
    mapping = AttributeMapping(
        target_scope="object",
        target_type="Entity",
        attribute_name="channel",
        source_expression="entities.channel",
    )
    serialized = mapping.model_dump(mode="json")

    issues = AttributeScopeValidator().validate(
        _schema(),
        _blueprint([mapping]),
    )
    codes = {issue.code for issue in issues}

    assert "semantic_role" not in serialized
    assert "temporal_behavior" not in serialized
    assert "scope_rationale" not in serialized
    assert "evidence_references" not in serialized
    assert "attribute_scope_rationale_missing" in codes
    assert "attribute_temporal_behavior_unresolved" in codes


@pytest.mark.parametrize("attribute_name", ["record_ref", "step_ref", "fk_value"])
def test_existing_direct_e2o_reference_can_be_preserved_as_event_payload(
    attribute_name,
):
    mapping = AttributeMapping(
        target_scope="event",
        target_type="Action Completed",
        attribute_name=attribute_name,
        source_expression="entities.entity_id",
        semantic_role="reference",
        temporal_behavior="event_specific",
        scope_rationale="Retain the identifier attached to this occurrence as payload.",
    )
    assert AttributeScopeValidator().validate(_schema(), _blueprint([mapping])) == []


@pytest.mark.parametrize(
    "expression", ["UPPER(entities.entity_id)", "CAST(entities.entity_id AS TEXT)"]
)
def test_transformed_reference_is_not_a_literal_e2o_payload_exemption(expression):
    mapping = AttributeMapping(
        target_scope="event",
        target_type="Action Completed",
        attribute_name="record_ref",
        source_expression=expression,
        semantic_role="reference",
        temporal_behavior="event_specific",
        scope_rationale="A transformed identifier.",
    )
    issues = AttributeScopeValidator().validate(_schema(), _blueprint([mapping]))
    assert any(i.code == "attribute_scope_suspicious" for i in issues)


def test_other_event_relation_or_join_does_not_justify_reference_payload():
    mapping = AttributeMapping(
        target_scope="event",
        target_type="Action Completed",
        attribute_name="record_ref",
        source_expression="entities.entity_id",
        semantic_role="reference",
        temporal_behavior="event_specific",
        scope_rationale="Literal source reference.",
    )
    blueprint = _blueprint([mapping])
    blueprint.event_to_object_mappings[0].join_path = "a_different_row_binding"
    issues = AttributeScopeValidator().validate(_schema(), blueprint)
    assert any(i.code == "attribute_scope_suspicious" for i in issues)


def test_reference_payload_still_needs_scope_rationale():
    mapping = AttributeMapping(
        target_scope="event",
        target_type="Action Completed",
        attribute_name="record_ref",
        source_expression="entities.entity_id",
        semantic_role="reference",
        temporal_behavior="event_specific",
    )
    issues = AttributeScopeValidator().validate(_schema(), _blueprint([mapping]))
    assert {i.code for i in issues} == {"attribute_scope_rationale_missing"}
