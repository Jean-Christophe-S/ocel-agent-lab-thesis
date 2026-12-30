"""A3 revision schemas expose the same component fields the parser validates."""

import json
import re
from copy import deepcopy

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from app.agents.blueprint import BlueprintAgent
from app.agents.blueprint_delta import BlueprintDelta, BlueprintDraft, merge_delta
from app.domain.models import BlueprintComponentPatch, BlueprintComponentReplacement
from app.evidence.models import PartialBlueprintProposal

COMPONENTS = {
    "object": (
        "ObjectMapping",
        {
            "object_type": "Asset",
            "source_table": "assets",
            "object_id_expression": "assets.id",
            "reference_sources": [
                {
                    "source_table": "observations",
                    "json_column": "references",
                    "evidence_references": ["json:observations:references"],
                }
            ],
        },
    ),
    "event": (
        "EventMapping",
        {
            "event_type": "Observed",
            "activity_label": "Observed",
            "source_table": "observations",
            "event_id_expression": "observations.id",
            "timestamp_expression": "observations.recorded_at",
            "time_contract": {"encoding": "iso8601", "justification": "Source clock"},
        },
    ),
    "e2o": (
        "EventObjectMapping",
        {
            "event_type": "Observed",
            "object_type": "Asset",
            "object_id_expression": "observations.asset_id",
            "qualifier": "reference",
        },
    ),
    "o2o": (
        "ObjectObjectMapping",
        {
            "source_object_type": "Asset",
            "target_object_type": "Location",
            "source_object_id_expression": "assets.id",
            "target_object_id_expression": "assets.location_id",
            "qualifier": "at",
            "relation_source": {
                "source_table": "assets",
                "source_column": "id",
                "target_column": "location_id",
                "evidence_references": ["fk:assets"],
            },
        },
    ),
    "attribute": (
        "AttributeMapping",
        {
            "target_scope": "object",
            "target_type": "Asset",
            "attribute_name": "label",
            "source_expression": "assets.label",
        },
    ),
    "join": (
        "JoinPath",
        {
            "name": "asset_location",
            "base_table": "assets",
            "joins": [
                {
                    "table": "locations",
                    "condition": "assets.location_id = locations.id",
                    "join_type": "inner",
                }
            ],
        },
    ),
    "identity_rule": (
        "EventIdentityRule",
        {
            "canonical_event_type": "Observed",
            "event_types": ["Seen", "Observed"],
            "identity_attributes": ["record_id"],
            "context_object_types": ["Asset"],
            "evidence_references": ["schema:observations"],
            "rationale": "Shared ID",
        },
    ),
    "coverage_decision": (
        "CoverageDecision",
        {
            "item_id": "source:logs",
            "disposition": "excluded",
            "rationale": "Outside the selected scope",
            "evidence_references": ["scope"],
        },
    ),
}


def resolve(schema, node):
    while "$ref" in node:
        node = schema["$defs"][node["$ref"].rsplit("/", 1)[1]]
    return node


def contract(schema, field, selector):
    root = resolve(schema, schema)
    items = resolve(schema, root["properties"][field]["items"])
    selector_field = "kind" if field == "additions" else "component_key"
    choices = []
    for branch in items["oneOf"]:
        condition = branch["properties"][selector_field]
        if condition.get("const") == selector or (
            "pattern" in condition and re.search(condition["pattern"], selector)
        ):
            choices.append(branch["properties"]["value"])
    return choices


def assert_local_refs_resolve(schema):
    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                assert node["$ref"].rsplit("/", 1)[1] in schema["$defs"]
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(schema)


@pytest.mark.parametrize("kind", COMPONENTS)
def test_typed_component_contract_and_runtime_rejection_agree(kind):
    schema = BlueprintDelta.model_json_schema()
    model_name, value = COMPONENTS[kind]
    for field, change in (
        ("additions", {"kind": kind, "value": value}),
        ("replacements", {"component_key": f"{kind}:test", "value": value}),
    ):
        selector = change.get("kind", change.get("component_key"))
        choices = contract(schema, field, selector)
        assert len(choices) == 1
        typed = resolve(schema, choices[0])
        assert typed["title"] == model_name
        assert typed["additionalProperties"] is False
        assert set(typed["required"]) <= value.keys()
        delta = BlueprintDelta.model_validate({field: [change], "rationale": "Test"})
        assert delta.model_dump()[field][0]["value"] == value
        bad = deepcopy(change)
        bad["value"]["invented_field"] = "unsupported"
        with pytest.raises(ValidationError) as exc:
            BlueprintDelta.model_validate({field: [bad], "rationale": "Test"})
        assert (field, 0, "value", "invented_field") in {
            error["loc"] for error in exc.value.errors()
        }


def test_attribute_schema_names_actual_expression_and_rejects_invented_aliases():
    schema = BlueprintDelta.model_json_schema()
    attribute = schema["$defs"]["AttributeMapping"]
    assert "source_expression" in attribute["required"]
    assert "value_expression" not in attribute["properties"]
    assert "value_type" not in attribute["properties"]
    value = deepcopy(COMPONENTS["attribute"][1])
    value["value_expression"] = value.pop("source_expression")
    value["value_type"] = "string"
    with pytest.raises(ValidationError) as exc:
        BlueprintDelta(
            additions=[{"kind": "attribute", "value": value}], rationale="Test"
        )
    errors = {error["loc"][-1]: error["type"] for error in exc.value.errors()}
    assert errors == {
        "source_expression": "missing",
        "value_expression": "extra_forbidden",
        "value_type": "extra_forbidden",
    }


@pytest.mark.parametrize("kind", ["filter", "assumption", "uncertainty", "scope"])
def test_string_component_contracts_and_scope_addition_boundary(kind):
    schema = BlueprintDelta.model_json_schema()
    assert contract(schema, "replacements", f"{kind}:test") == [{"type": "string"}]
    BlueprintDelta(
        replacements=[{"component_key": kind, "value": "Text"}], rationale="Test"
    )
    with pytest.raises(ValidationError, match="requires a string"):
        BlueprintDelta(
            replacements=[{"component_key": kind, "value": {}}], rationale="Test"
        )
    if kind == "scope":
        assert not contract(schema, "additions", kind)
        with pytest.raises(ValidationError):
            BlueprintDelta(
                additions=[{"kind": kind, "value": "Text"}], rationale="Test"
            )
    else:
        assert contract(schema, "additions", kind) == [{"type": "string"}]
        BlueprintDelta(additions=[{"kind": kind, "value": "Text"}], rationale="Test")


@pytest.mark.parametrize("key", ["unknown:x", "objectish:x", "scope\n", ":event"])
def test_unknown_replacement_kinds_are_not_advertised_or_accepted(key):
    assert not contract(BlueprintDelta.model_json_schema(), "replacements", key)
    with pytest.raises(ValidationError, match="Unknown blueprint component kind"):
        BlueprintDelta(
            replacements=[{"component_key": key, "value": "Text"}], rationale="Test"
        )


def test_null_values_keep_generic_patch_support_but_are_rejected_for_a3():
    replacement = BlueprintComponentReplacement(
        component_key="object:Asset", value=None
    )
    assert replacement.value is None
    for kind in [*COMPONENTS, "filter", "assumption", "uncertainty", "scope"]:
        value_schema = contract(
            BlueprintDelta.model_json_schema(), "replacements", kind
        )
        assert len(value_schema) == 1
        assert (
            resolve(BlueprintDelta.model_json_schema(), value_schema[0])["type"]
            != "null"
        )
        with pytest.raises(ValidationError):
            BlueprintDelta(
                replacements=[{"component_key": kind, "value": None}], rationale="Test"
            )


@pytest.mark.parametrize("mode", ["validation", "serialization"])
def test_refs_are_shared_complete_and_honor_schema_generation_options(mode):
    schema = BlueprintDelta.model_json_schema(
        mode=mode, by_alias=False, ref_template="#/components/{model}"
    )
    assert_local_refs_resolve(schema)
    for kind, (model_name, _) in COMPONENTS.items():
        addition = contract(schema, "additions", kind)[0]
        replacement = contract(schema, "replacements", kind)[0]
        assert addition == replacement == {"$ref": f"#/components/{model_name}"}
    assert {
        "TimeContract",
        "JsonReferenceSource",
        "ExplicitRelationSource",
        "JsonRelationSource",
        "JoinStep",
    } <= schema["$defs"].keys()


def test_shared_patch_schemas_and_colliding_definition_names_remain_independent():
    unrelated = create_model(
        "AttributeMapping", flag=(bool, ...), __config__=ConfigDict(extra="forbid")
    )

    class Wrapper(BaseModel):
        patch: BlueprintComponentPatch
        delta: BlueprintDelta
        other: unrelated

    schema = Wrapper.model_json_schema()
    assert_local_refs_resolve(schema)
    patch = resolve(schema, schema["properties"]["patch"])
    generic = resolve(schema, patch["properties"]["additions"]["items"])
    assert "oneOf" not in generic
    assert "anyOf" in generic["properties"]["value"]
    delta = resolve(schema, schema["properties"]["delta"])
    attribute = resolve(
        schema, contract({**schema, **delta}, "additions", "attribute")[0]
    )
    other = resolve(schema, schema["properties"]["other"])
    assert "source_expression" in attribute["required"]
    assert other["required"] == ["flag"]
    assert (
        BlueprintComponentPatch.model_json_schema()["$defs"][
            "BlueprintComponentAddition"
        ]
        == generic
    )


def test_initial_and_parser_repair_prompts_publish_the_full_contract_without_calls():
    class NoCallsProvider:
        def generate(self, request):
            raise AssertionError("Schema tests must not call a provider")

    agent = BlueprintAgent(NoCallsProvider(), execution_mode="llm")
    initial = agent._build_prompt({"task": "revision"}, BlueprintDelta)
    repair = agent._build_repair_prompt(BlueprintDelta, "{}", ["Invalid value"])
    schemas = [
        json.loads(
            initial.split("Response schema:\n", 1)[1].split(
                "\n\nInput artifact JSON:", 1
            )[0]
        ),
        json.loads(
            repair.split("Required schema:\n", 1)[1].split("\n\nPrevious response:", 1)[
                0
            ]
        ),
    ]
    for schema in schemas:
        assert {name for name, _ in COMPONENTS.values()} <= schema["$defs"].keys()
        assert "source_expression" in schema["$defs"]["AttributeMapping"]["required"]
        assert_local_refs_resolve(schema)
    # Runtime prompts advertise executable probes only; legacy probe enums
    # remain readable in saved artifacts. All other schema content is intact.
    from app.evidence.profiling import SUPPORTED_PROBES

    expected = BlueprintDelta.model_json_schema()
    probe = expected["$defs"]["EvidenceQuestionType"]
    probe["enum"] = [value for value in probe["enum"] if value in SUPPORTED_PROBES]
    assert schemas[0] == schemas[1] == expected
    assert {
        "ActivityInterpretation", "SemanticInterpretation"
    } <= schemas[0]["$defs"].keys()


def test_one_validation_result_reports_all_component_failures_with_locations():
    event = deepcopy(COMPONENTS["event"][1])
    event["evidence_references"] = ["unsupported event field"]
    attribute = deepcopy(COMPONENTS["attribute"][1])
    attribute["value_expression"] = attribute.pop("source_expression")
    attribute["value_type"] = "string"
    obj = deepcopy(COMPONENTS["object"][1])
    obj["object_id_expression"] = 42
    with pytest.raises(ValidationError) as exc:
        BlueprintDelta(
            additions=[
                {"kind": "event", "value": event},
                {"kind": "attribute", "value": attribute},
            ],
            replacements=[{"component_key": "object:Asset", "value": obj}],
            rationale="All defects should reach the existing repair",
        )
    assert {error["loc"] for error in exc.value.errors()} == {
        ("additions", 0, "value", "evidence_references"),
        ("additions", 1, "value", "source_expression"),
        ("additions", 1, "value", "value_expression"),
        ("additions", 1, "value", "value_type"),
        ("replacements", 0, "value", "object_id_expression"),
    }
    agent = BlueprintAgent(object(), execution_mode="llm")
    _, errors = agent._parse_structured_response(
        json.dumps(
            {
                "additions": [
                    {"kind": "event", "value": event},
                    {"kind": "attribute", "value": attribute},
                ],
                "rationale": "Test",
            }
        ),
        BlueprintDelta,
    )
    repair = agent._build_repair_prompt(BlueprintDelta, "{}", errors)
    assert "additions.0.value.evidence_references" in repair
    assert "additions.1.value.source_expression" in repair
    assert "additions.1.value.value_type" in repair


def test_merge_still_requires_supplied_keys_and_preserves_component_identity():
    current = BlueprintDraft(
        partial_blueprint_proposal=PartialBlueprintProposal(
            target_process="Lifecycle",
            extraction_scope="Selected assets",
            object_mappings=[COMPONENTS["object"][1]],
        ),
        rationale="Initial plan",
    ).to_envelope("sha256:" + "a" * 64)
    value = deepcopy(COMPONENTS["object"][1])
    value["object_type"] = "Renamed"
    for key, match in [
        ("object:Asset", "identity"),
        ("object:unknown", "supplied component"),
    ]:
        delta = BlueprintDelta(
            replacements=[{"component_key": key, "value": value}], rationale="Test"
        )
        with pytest.raises(ValueError, match=match):
            merge_delta(current, delta, current.input_artifact_signature)
