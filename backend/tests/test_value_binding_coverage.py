from copy import deepcopy
from types import SimpleNamespace

from test_source_lookup_recipes import blueprint_from_recipes, source_schema

from app.domain.models import AttributeMapping
from app.validation.expression_joins import value_references
from app.validation.semantic_coverage import source_coverage


def report(schema, blueprint):
    selection = SimpleNamespace(
        selected_candidate=SimpleNamespace(relevant_tables=schema.table_names)
    )
    return {
        item["item_id"]: item
        for item in source_coverage(schema, blueprint, selection)["items"]
    }


def test_clock_and_activity_lookup_usage_is_accounted_without_inventing_types():
    schema = source_schema()
    blueprint, _ = blueprint_from_recipes(schema)
    original = deepcopy(blueprint.model_dump())
    items = report(schema, blueprint)
    for name in ["clock", "kinds"]:
        item = items["table:" + name]
        assert item["status"] == "mapped"
        assert item["usage_basis"] == "value_binding"
        assert item["value_bindings"]
    label = items["attribute:kinds.label"]
    assert label["status"] == "mapped"
    assert label["value_binding_roles"] == ["activity"]
    assert "not a separately exported attribute" in label["interpretation"]
    assert (
        items["table:clock"]["value_bindings"][0]["destination"] == "events.timestamp"
    )
    assert blueprint.model_dump() == original
    assert not blueprint.object_mappings
    assert len(blueprint.event_mappings) == 2
    assert len(blueprint.attribute_mappings) == 2  # raw activity IDs only


def test_attribute_lookup_predicate_keys_are_dependencies_not_exported_values():
    schema = source_schema()
    blueprint, _ = blueprint_from_recipes(schema)
    for event in blueprint.event_mappings:
        event.activity_expression = None
    blueprint.attribute_mappings = [
        AttributeMapping(
            target_scope="event",
            target_type=blueprint.event_mappings[0].event_type,
            attribute_name="source_label",
            source_expression=(
                "(SELECT k.label FROM kinds k WHERE k.id = observations.event_type_id)"
            ),
        )
    ]
    items = report(schema, blueprint)
    assert items["table:kinds"]["status"] == "mapped"
    assert items["attribute:kinds.label"]["status"] == "mapped"
    assert items["attribute:observations.event_type_id"]["status"] == "unresolved"
    dependencies = items["table:observations"]["value_bindings"]
    key = next(
        item
        for item in dependencies
        if item["role"] == "attribute"
        and item["source_column"] == "observations.event_type_id"
    )
    assert key["value_contribution"] is False


def test_unreferenced_lookup_table_remains_unresolved():
    schema = source_schema()
    blueprint, _ = blueprint_from_recipes(schema)
    for event in blueprint.event_mappings:
        event.activity_expression = None
    items = report(schema, blueprint)
    assert items["table:kinds"]["status"] == "unresolved"
    assert items["attribute:kinds.label"]["status"] == "unresolved"


def test_value_reference_parser_retains_aliases_and_nested_values_not_predicates():
    assert value_references(
        "(SELECT k.label FROM kinds k WHERE k.id = observations.kind_id)"
    ) == [("kinds", "label")]
    assert value_references(
        "COALESCE((SELECT k.label FROM kinds k "
        "WHERE k.id = observations.kind_id), observations.raw_label)"
    ) == [("kinds", "label"), ("observations", "raw_label")]
    assert value_references("'observations.kind_id'") == []
    assert value_references("SELECT broken(") == []
