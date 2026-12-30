import json
from copy import deepcopy

from app.agents.blueprint_delta import BlueprintDelta, BlueprintDraft, merge_delta
from app.agents.context import (
    focused_patch_payload,
    intern_prompt_context,
    pack_prompt_records,
)
from app.domain.models import ExtractionBlueprint
from app.evidence.agent3_loop import _component_payloads
from app.evidence.models import PartialBlueprintProposal


def resolve_prompt_view(value):
    shared = value.get("shared_context", {})

    def resolve(item):
        if isinstance(item, dict):
            if set(item) == {"$context_ref"}:
                return resolve(shared[item["$context_ref"]])
            if set(item) == {"$record_fields", "$record_rows"}:
                fields = resolve(item["$record_fields"])
                rows = resolve(item["$record_rows"])
                return [dict(zip(fields, row, strict=True)) for row in rows]
            return {key: resolve(child) for key, child in item.items()}
        if isinstance(item, list):
            return [resolve(child) for child in item]
        return item

    source = dict(value)
    for generated_key in (
        "shared_context",
        "shared_context_note",
        "record_context_note",
    ):
        source.pop(generated_key, None)
    return resolve(source)


def test_lossless_records_and_shared_profiles_preserve_complete_inventory_and_ids():
    columns = [
        {
            "name": "column_" + str(i),
            "data_type": "INTEGER",
            "nullable": i % 2 == 0,
            "is_primary_key": i == 0,
            "metadata": {"occupancy": "empty"},
        }
        for i in range(24)
    ]
    profile = {
        "evidence_id": "json:stream:refs",
        "complete": False,
        "reference_family_hypotheses": [
            {
                "array_path": "$",
                "value_prefix": "Family-" + str(i),
                "sample_occurrences": i,
            }
            for i in range(40)
        ],
    }
    payload = {
        "schema_context": {
            "tables": [
                {"name": "populated", "columns": columns, "row_count": 500},
                {"name": "empty_but_present", "columns": columns, "row_count": 0},
            ],
            "metadata": {"profile": profile},
        },
        "catalog": {"profile": profile},
        "pending_item_ids": [
            "reference:stream.refs:$:Family-" + str(i) for i in range(100)
        ],
        "validation_issues": [{"observed": profile, "evidence": profile}],
    }
    before = deepcopy(payload)
    compact = intern_prompt_context(pack_prompt_records(payload))
    assert resolve_prompt_view(compact) == before
    assert len(json.dumps(compact)) < len(json.dumps(payload)) * 0.55
    assert payload == before
    assert "json:stream:refs" in json.dumps(compact)
    assert all(item in json.dumps(compact) for item in payload["pending_item_ids"])


def test_reserved_markers_in_source_are_not_misinterpreted_as_generated_references():
    value = {"source_metadata": {"$context_ref": "attacker"}}
    assert intern_prompt_context(value) is value
    value = {"source_metadata": {"$record_fields": ["not_protocol"]}}
    assert pack_prompt_records(value) is value


def test_shared_long_strings_preserve_sql_escapes_whitespace_and_distinct_values():
    expression = (
        "CASE WHEN source.code = 'A' THEN 'a  b' ELSE 'c' END || "
        "json_extract(source.payload, '$.references[0].id') "
    ) * 8
    explanation = (
        'Keep "quotes", \\paths, tabs\tand newlines\n\u00e4\u03bb\U0001f680 ' * 20
    )
    payload = {
        "current_components": {
            f"e2o:Observed:Entity-{i}": {
                "object_id_expression": expression,
                "description": explanation,
                "qualifier": "reference",
                "nullable": None,
                "enabled": False,
                "evidence_ids": [f"column:source.id:{i}"],
            }
            for i in range(20)
        },
        "similar_but_distinct": expression + " ",
    }
    before = deepcopy(payload)
    compact = intern_prompt_context(payload)
    wire = json.loads(json.dumps(compact))
    assert resolve_prompt_view(wire) == before
    assert payload == before
    assert len(json.dumps(compact)) < len(json.dumps(before)) / 3
    assert expression in compact["shared_context"].values()
    assert explanation in compact["shared_context"].values()
    assert compact["similar_but_distinct"] == expression + " "


def test_unique_long_strings_and_small_repetitions_do_not_expand_the_prompt():
    payload = {
        "unique": ["x" * 500, "y" * 500],
        "short": ["retain this literal"] * 20,
    }
    assert intern_prompt_context(payload) is payload
    # The decoding note would outweigh the saving for this pair of strings.
    small_pair = {"a": "x" * 256, "b": "x" * 256}
    assert intern_prompt_context(small_pair) is small_pair


def test_strings_repeated_only_inside_shared_parents_keep_the_existing_encoding():
    profile = {"explanation": "exact source evidence " * 30, "nullable": None}
    payload = {"profiles": [deepcopy(profile) for _ in range(20)]}
    compact = intern_prompt_context(payload)
    assert resolve_prompt_view(compact) == payload
    assert all(
        not isinstance(value, str) for value in compact["shared_context"].values()
    )
    assert "expand strings verbatim" not in compact["shared_context_note"]


def proposal():
    return PartialBlueprintProposal(
        target_process="All streams",
        extraction_scope="both streams",
        object_mappings=[
            {
                "object_type": "Unit",
                "source_table": "stream_a",
                "object_id_expression": "stream_a.unit_id",
            }
        ],
        event_mappings=[
            {
                "event_type": "A" if name == "stream_a" else "B",
                "activity_label": name,
                "source_table": name,
                "event_id_expression": name + ".id",
                "timestamp_expression": name + ".time",
            }
            for name in ["stream_a", "stream_b"]
        ],
        event_to_object_mappings=[
            {
                "event_type": event,
                "object_type": "Unit",
                "object_id_expression": table + ".unit_id",
                "qualifier": "reference",
            }
            for event, table in [("A", "stream_a"), ("B", "stream_b")]
        ],
    )


def test_focus_preserves_full_definitions_and_explicit_omitted_inventory():
    p = proposal()
    components = _component_payloads(p)
    payload = {
        "task": "targeted_blueprint_evidence_revision",
        "current_components": components,
        "new_evidence_bundle": {"items": [{"tables": ["stream_a"]}]},
        "coverage_decision_work": {
            "items": [{"item_id": "event:stream_a.time", "source": "stream_a.time"}],
            "deferred_item_ids": ["event:stream_b.time"],
        },
        "relevant_schema": {"tables": [{"name": "stream_b", "row_count": 200}]},
        "relevant_catalog": {
            "timestamp_evidence": [{"evidence_id": "time:stream_b.time"}]
        },
    }
    before = deepcopy(payload)
    focused = focused_patch_payload(payload, "agent_3_blueprint")
    assert "event:A" in focused["current_components"]
    assert "object:Unit" in focused["current_components"]
    assert "event:B" not in focused["current_components"]
    assert "event:B" in focused["component_context"]["omitted_component_inventory"]
    assert set(focused["component_context"]["all_component_keys"]) == set(components)
    assert focused["coverage_decision_work"] == payload["coverage_decision_work"]
    assert focused["relevant_schema"] == payload["relevant_schema"]
    assert focused["relevant_catalog"] == payload["relevant_catalog"]
    assert payload == before
    updated_value = deepcopy(components["event:A"])
    updated_value["description"] = "Focused observation"
    signature = "sha256:" + "a" * 64
    current = BlueprintDraft(
        partial_blueprint_proposal=p, rationale="Initial"
    ).to_envelope(signature)
    updated = merge_delta(
        current,
        BlueprintDelta(
            replacements=[{"component_key": "event:A", "value": updated_value}],
            rationale="Focused patch",
        ),
        signature,
    )
    assert (
        _component_payloads(updated.partial_blueprint_proposal)["event:B"]
        == components["event:B"]
    )


def test_repair_removes_only_proven_duplicate_blueprint_body():
    p = proposal()
    blueprint = ExtractionBlueprint.model_validate(p.model_dump())
    payload = {
        "current_components": _component_payloads(p),
        "extraction_blueprint": blueprint.model_dump(),
        "validation_issues": [
            {"issue_id": "issue-a", "affected_mapping_ids": ["event_mapping:A"]}
        ],
    }
    compact = focused_patch_payload(payload, "agent_5_validation_repair")
    assert (
        compact["extraction_blueprint"]["component_definitions_in"]
        == "current_components"
    )
    assert "event:A" in compact["current_components"]
    divergent = deepcopy(payload)
    divergent["extraction_blueprint"]["assumptions"] = ["A different artifact"]
    assert (
        focused_patch_payload(divergent, "agent_5_validation_repair")[
            "extraction_blueprint"
        ]
        == divergent["extraction_blueprint"]
    )


def test_unfocused_patch_keeps_all_component_definitions():
    components = _component_payloads(proposal())
    payload = {
        "task": "targeted_blueprint_evidence_revision",
        "current_components": components,
    }
    assert (
        focused_patch_payload(payload, "agent_3_blueprint")["current_components"]
        == components
    )


def test_relation_focus_retains_parallel_sources_but_not_unrelated_operators():
    components = {
        "o2o:Part:Batch": {
            "source_object_type": "Part", "target_object_type": "Batch",
            "source_object_id_expression": "records.part_id",
            "target_object_id_expression": "records.batch_id",
            "relation_source": {"source_table": "records"},
        },
        "o2o:Part:Batch:2": {
            "source_object_type": "Part", "target_object_type": "Batch",
            "json_relation_source": {"source_table": "archive"},
        },
        "o2o:Device:Location": {
            "source_object_type": "Device", "target_object_type": "Location",
            "relation_source": {"source_table": "configuration"},
        },
    }
    payload = {
        "task": "targeted_blueprint_evidence_revision",
        "current_components": components,
        "new_evidence_bundle": {"items": [{"tables": ["records"]}]},
    }
    original = deepcopy(payload)
    focused = focused_patch_payload(payload, "agent_3_blueprint")
    assert set(focused["current_components"]) == {
        "o2o:Part:Batch", "o2o:Part:Batch:2",
    }
    assert (
        focused["current_components"]["o2o:Part:Batch:2"]
        == components["o2o:Part:Batch:2"]
    )
    assert (
        "o2o:Device:Location"
        in focused["component_context"]["omitted_component_inventory"]
    )
    assert payload == original


def test_relation_review_on_new_source_includes_existing_same_endpoint_mapping():
    payload = {
        "task": "targeted_blueprint_evidence_revision",
        "current_components": {
            "o2o:Part:Batch": {
                "source_object_type": "Part", "target_object_type": "Batch",
                "json_relation_source": {"source_table": "old_stream"},
            },
        },
        "new_evidence_bundle": {"items": [{"tables": ["new_stream"]}]},
        "o2o_decision_work": {"items": [{
            "source_table": "new_stream",
            "existing_endpoint_candidates": [
                {"side": "source", "objects": [{"object_type": "Part"}]},
                {"side": "target", "objects": [{"object_type": "Batch"}]},
            ],
        }]},
    }
    focused = focused_patch_payload(payload, "agent_3_blueprint")
    assert focused["current_components"] == payload["current_components"]
    # This only exposes existing definitions; no relation is created or verified.
    assert focused["o2o_decision_work"] == payload["o2o_decision_work"]


def test_relation_focus_follows_join_paths_and_qualified_value_expressions():
    components = {
        "join:links": {"base_table": "parts", "joins": [{"table": "observations"}]},
        "o2o:Part:Batch": {
            "source_object_type": "Part", "target_object_type": "Batch",
            "join_path": "links",
        },
        "o2o:Unit:Station": {
            "source_object_type": "Unit", "target_object_type": "Station",
            "source_object_id_expression": "observations.unit_id",
            "target_object_id_expression": "observations.station_id",
        },
    }
    payload = {
        "task": "targeted_blueprint_evidence_revision",
        "current_components": components,
        "new_evidence_bundle": {"items": [{"tables": ["observations"]}]},
    }
    focused = focused_patch_payload(payload, "agent_3_blueprint")
    assert focused["current_components"] == components


def test_request_estimate_and_trace_use_same_view_but_save_complete_input():
    from app.agents.blueprint import BlueprintAgent
    from app.llm.types import LLMResponse

    class CapturingProvider:
        request = None

        def generate(self, request):
            self.request = request
            return LLMResponse(
                content=BlueprintDelta(rationale="No changes").model_dump_json()
            )

    payload = {
        "descriptors": [
            {
                "evidence_id": "source-" + str(i),
                "source_table": "records",
                "details": "x" * 500,
            }
            for i in range(16)
        ]
    }
    payload["mirror"] = deepcopy(payload["descriptors"])
    provider = CapturingProvider()
    agent = BlueprintAgent(provider, execution_mode="llm")
    expected = agent.structured_prompt_utf8_upper_bound(payload, BlueprintDelta)
    agent._request_structured_output(
        input_payload=payload, response_model=BlueprintDelta
    )
    assert expected == len(
        (agent.prompt_template + provider.request.prompt).encode("utf-8")
    )
    assert agent.last_trace.input_snapshot == payload
    assert "$record_fields" in provider.request.prompt
    assert "$context_ref" in provider.request.prompt
    assert agent.last_trace.rendered_prompt.endswith(provider.request.prompt)
