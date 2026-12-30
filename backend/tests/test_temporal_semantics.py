import sqlite3
from types import SimpleNamespace

from app.agents.sql_generation import _event_where
from app.domain.models import EventMapping, TimeContract
from app.ocel.builder import OCELBuilder
from app.ocel.models import (
    IntermediateEvent,
    IntermediateEventObjectRelation,
    IntermediateObject,
    IntermediateObjectAttribute,
    IntermediateTables,
)
from app.ocel.temporal import temporal_diagnostics
from app.validation.timestamps import normalize_timestamp


def test_ties_preserved_without_asserted_edges_and_initials_not_changes():
    t = IntermediateTables(
        events=[
            IntermediateEvent(event_id=e, activity=e, timestamp="2026-01-01T00:00:00Z")
            for e in ["a", "b"]
        ],
        objects=[IntermediateObject(object_id="o", object_type="Item")],
        event_object_relations=[
            IntermediateEventObjectRelation(
                event_id=e, object_id="o", qualifier="primary"
            )
            for e in ["a", "b"]
        ],
        object_attributes=[
            IntermediateObjectAttribute(
                object_id="o", attribute_name="name", attribute_value="A"
            )
        ],
    )
    log = OCELBuilder().build(t)
    report = temporal_diagnostics(log, t, SimpleNamespace(event_mappings=[]))
    assert report["global_tied_event_count"] == 2
    assert report["object_tie_group_count"] == 1
    assert report["definite_directly_follows_count"] == 0
    assert report["attribute_changes_outside_span_count"] == 0
    assert len(log.events) == 2


def test_explicit_coincidence_filter_keeps_real_updates_and_missing_references():
    contract = TimeContract(
        encoding="epoch_milliseconds", timezone="UTC", justification="Source schema"
    )
    created = EventMapping(
        event_type="Created",
        activity_label="Created",
        source_table="items",
        event_id_expression="items.id",
        timestamp_expression="items.created",
        time_contract=contract,
    )
    updated = EventMapping(
        event_type="Updated",
        activity_label="Updated",
        source_table="items",
        event_id_expression="items.id",
        timestamp_expression="items.updated",
        time_contract=contract,
        exclude_if_coincident_with="Created",
        coincidence_evidence=["source-contract"],
        coincidence_rationale="Initialization copies creation time",
    )
    blueprint = SimpleNamespace(event_mappings=[created, updated])
    with sqlite3.connect(":memory:") as c:
        c.create_function("ocel_timestamp", 2, normalize_timestamp)
        c.executescript(
            "create table items(id integer, created integer, updated integer); "
            "insert into items values (1,1000,1000),(2,1000,2000),(3,NULL,3000);"
        )
        assert c.execute(
            "select id from items where " + _event_where(updated, blueprint)
        ).fetchall() == [(2,), (3,)]
        updated.exclude_if_coincident_with = None
        assert c.execute(
            "select id from items where " + _event_where(updated, blueprint)
        ).fetchall() == [(1,), (2,), (3,)]
