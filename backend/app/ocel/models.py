from typing import Literal

from pydantic import Field

from app.domain.models import ArtifactModel, JsonValue


class IntermediateEvent(ArtifactModel):
    event_id: str
    activity: str | None = None
    timestamp: str | None = None
    attributes: dict[str, JsonValue] = Field(default_factory=dict)
    source: dict[str, JsonValue] = Field(default_factory=dict)


class IntermediateObject(ArtifactModel):
    object_id: str
    object_type: str
    attributes: dict[str, JsonValue] = Field(default_factory=dict)
    source: dict[str, JsonValue] = Field(default_factory=dict)


class IntermediateEventObjectRelation(ArtifactModel):
    event_id: str
    object_id: str
    qualifier: str | None = None
    attributes: dict[str, JsonValue] = Field(default_factory=dict)


class IntermediateObjectObjectRelation(ArtifactModel):
    object_id_1: str
    object_id_2: str
    qualifier: str | None = None
    attributes: dict[str, JsonValue] = Field(default_factory=dict)


class IntermediateEventAttribute(ArtifactModel):
    event_id: str
    attribute_name: str
    attribute_value: JsonValue


class IntermediateObjectAttribute(ArtifactModel):
    object_id: str
    object_type: str | None = None
    attribute_name: str
    attribute_value: JsonValue

    temporal_kind: Literal["static", "initial", "snapshot", "change"] = "initial"
    attribute_time: str | None = None
    source_evidence: list[str] = Field(default_factory=list)


class IntermediateTables(ArtifactModel):
    """Validated table-shaped bridge between SQL generation and OCEL building."""

    events: list[IntermediateEvent] = Field(default_factory=list)
    objects: list[IntermediateObject] = Field(default_factory=list)
    event_object_relations: list[IntermediateEventObjectRelation] = Field(
        default_factory=list
    )
    object_object_relations: list[IntermediateObjectObjectRelation] = Field(
        default_factory=list
    )
    event_attributes: list[IntermediateEventAttribute] = Field(default_factory=list)
    object_attributes: list[IntermediateObjectAttribute] = Field(default_factory=list)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class OCELEvent(ArtifactModel):
    event_id: str
    activity: str
    timestamp: str
    attributes: dict[str, JsonValue] = Field(default_factory=dict)


class OCELAttributeChange(ArtifactModel):
    attribute_name: str
    attribute_value: JsonValue
    timestamp: str
    source_evidence: list[str] = Field(default_factory=list)


class OCELObject(ArtifactModel):
    object_id: str
    object_type: str
    attributes: dict[str, JsonValue] = Field(default_factory=dict)

    attribute_changes: list[OCELAttributeChange] = Field(default_factory=list)


class OCELEventObjectRelation(ArtifactModel):
    event_id: str
    object_id: str
    qualifier: str | None = None


class OCELObjectObjectRelation(ArtifactModel):
    object_id_1: str
    object_id_2: str
    qualifier: str | None = None


class OCELLog(ArtifactModel):
    """Internal OCEL-like representation used before final PM4Py integration."""

    events: list[OCELEvent]
    objects: list[OCELObject]
    event_object_relations: list[OCELEventObjectRelation]
    object_object_relations: list[OCELObjectObjectRelation] = Field(
        default_factory=list
    )
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
