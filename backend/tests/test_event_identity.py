import pytest

from app.domain.models import EventIdentityRule
from app.ocel.builder import OCELBuilder, OCELConstructionError
from app.ocel.identity import reconcile_event_identity
from app.ocel.models import (
    IntermediateEvent,
    IntermediateEventAttribute,
    IntermediateEventObjectRelation,
    IntermediateObject,
    IntermediateTables,
)


def fixture():
    rule = EventIdentityRule(
        canonical_event_type="Measure",
        event_types=["Measure", "Copy"],
        identity_attributes=["key", "step"],
        context_object_types=["Execution"],
        evidence_references=["identity:verified"],
        rationale="Same source occurrence",
    )
    t = IntermediateTables(
        events=[
            IntermediateEvent(
                event_id=id,
                activity=typ,
                timestamp="2026-01-01T00:00:00Z",
                attributes={"event_type": typ, "source_table": typ},
            )
            for id, typ in [("a", "Measure"), ("b", "Copy")]
        ],
        objects=[
            IntermediateObject(object_id="r", object_type="Execution"),
            IntermediateObject(object_id="m", object_type="Artifact"),
        ],
        event_object_relations=[
            IntermediateEventObjectRelation(
                event_id=e, object_id=o, qualifier="participates"
            )
            for e, o in [("a", "r"), ("b", "r"), ("b", "m")]
        ],
        event_attributes=[
            IntermediateEventAttribute(event_id=e, attribute_name=k, attribute_value=v)
            for e in ["a", "b"]
            for k, v in [("key", "score"), ("step", 1), ("value", 0.5)]
        ],
    )
    return t, rule


def test_reconciliation_preserves_extra_links_and_provenance():
    tables, rule = fixture()
    result = reconcile_event_identity(tables, [rule])
    assert len(result.events) == 1
    assert {(r.event_id, r.object_id) for r in result.event_object_relations} == {
        ("a", "r"),
        ("a", "m"),
    }
    assert len(result.metadata["event_identity_lineage"][0]["representations"]) == 2
    assert len(tables.events) == 2  # Raw artifacts unchanged.
    assert len(OCELBuilder().build(result).events) == 1


def test_no_implicit_fuzzy_merge():
    tables, _ = fixture()
    assert len(reconcile_event_identity(tables, []).events) == 2


@pytest.mark.parametrize("change", ["time", "value", "missing_key"])
def test_conflicting_or_incomplete_identity_rejected(change):
    tables, rule = fixture()
    if change == "time":
        tables.events[1].timestamp = "2026-01-01T00:00:01Z"
    elif change == "value":
        tables.event_attributes[-1].attribute_value = 0.7
    else:
        tables.event_attributes = [
            a
            for a in tables.event_attributes
            if not (a.event_id == "b" and a.attribute_name == "key")
        ]
    with pytest.raises(OCELConstructionError):
        reconcile_event_identity(tables, [rule])


def test_different_occurrences_remain_separate():
    tables, rule = fixture()
    next(
        a
        for a in tables.event_attributes
        if a.event_id == "b" and a.attribute_name == "step"
    ).attribute_value = 2
    assert len(reconcile_event_identity(tables, [rule]).events) == 2


def association_fixture():
    tables, rule = fixture()
    tables.objects.append(IntermediateObject(object_id="m2", object_type="Artifact"))
    tables.events.append(tables.events[1].model_copy(update={"event_id": "c"}))
    tables.event_attributes.extend(
        [
            attribute.model_copy(update={"event_id": "c"})
            for attribute in list(tables.event_attributes)
            if attribute.event_id == "b"
        ]
    )
    tables.event_object_relations.extend(
        [
            IntermediateEventObjectRelation(
                event_id="c", object_id=object_id, qualifier="participates"
            )
            for object_id in ["r", "m2"]
        ]
    )
    return tables, rule


def test_many_association_rows_preserve_one_occurrence_and_all_links():
    tables, rule = association_fixture()
    rule.association_object_types = ["Artifact"]
    result = reconcile_event_identity(tables, [rule])
    assert len(result.events) == 1
    assert {
        (link.event_id, link.object_id) for link in result.event_object_relations
    } == {("a", "r"), ("a", "m"), ("a", "m2")}
    assert len(result.metadata["event_identity_lineage"][0]["representations"]) == 3
    assert len(tables.events) == 3


def test_same_representation_still_requires_explicit_association_contract():
    tables, rule = association_fixture()
    with pytest.raises(OCELConstructionError, match="distinct evidenced associations"):
        reconcile_event_identity(tables, [rule])


@pytest.mark.parametrize(
    "defect",
    [
        "repeated_association",
        "missing_association",
        "different_context",
        "different_value",
    ],
)
def test_association_contract_does_not_hide_real_duplicates_or_conflicts(defect):
    tables, rule = association_fixture()
    rule.association_object_types = ["Artifact"]
    if defect == "repeated_association":
        tables.event_object_relations[-1].object_id = "m"
    elif defect == "missing_association":
        tables.event_object_relations.pop()
    elif defect == "different_context":
        tables.objects.append(
            IntermediateObject(object_id="r2", object_type="Execution")
        )
        # A fixed non-identity context must not disappear through reconciliation.
        tables.objects.append(
            IntermediateObject(object_id="container", object_type="Container")
        )
        tables.event_object_relations.append(
            IntermediateEventObjectRelation(
                event_id="c", object_id="container", qualifier="context"
            )
        )
    else:
        next(
            a
            for a in tables.event_attributes
            if a.event_id == "c" and a.attribute_name == "value"
        ).attribute_value = 0.8
    with pytest.raises(OCELConstructionError):
        reconcile_event_identity(tables, [rule])


def test_association_type_cannot_be_identity_context():
    _, rule = fixture()
    with pytest.raises(ValueError, match="cannot also define"):
        EventIdentityRule.model_validate(
            {**rule.model_dump(), "association_object_types": ["Execution"]}
        )
