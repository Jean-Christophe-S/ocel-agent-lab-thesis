"""Prompt-only context views; persisted source artifacts remain complete."""

import hashlib
import json
from copy import deepcopy

from app.domain.extraction_input import extraction_input_payload
from app.domain.models import SchemaContext, SchemaEvidenceCatalog


def scoped_payload(payload: dict, stage: str) -> dict:
    result = dict(payload)
    schema = payload.get("schema_context")
    catalog = payload.get("schema_evidence_catalog")
    if isinstance(schema, (SchemaContext, dict)):
        result.update(extraction_input_payload(schema))
    if not isinstance(schema, SchemaContext) or not isinstance(
        catalog, SchemaEvidenceCatalog
    ):
        return result
    selected = payload.get("process_selection")
    tables = set(schema.table_names)
    paths = list(catalog.path_candidates)
    if selected is not None:
        tables = set(selected.selected_candidate.relevant_tables)
        paths = [
            p for p in paths if p.source_table in tables and p.target_table in tables
        ]
        # Retain bridge tables for every supplied alternative, not just the endpoints.
        for path in paths:
            for step in path.steps:
                tables.update((step.source_table, step.target_table))
    elif stage == "agent_1_candidate_processes":
        # A1 decides scope. Keep the complete edge graph and direct paths.
        paths = [p for p in paths if len(p.steps) == 1]
    snapshot = deepcopy(schema.model_dump(mode="json"))
    snapshot["tables"] = [t for t in snapshot["tables"] if t["name"] in tables]
    for table in snapshot["tables"]:
        table["sample_rows"] = (table.get("sample_rows") or [])[:3]
        table["foreign_keys"] = [
            fk for fk in table.get("foreign_keys", []) if fk["target_table"] in tables
        ]
    for key in ("foreign_keys", "inferred_relations"):
        snapshot[key] = [
            edge
            for edge in snapshot.get(key, [])
            if edge["source_table"] in tables and edge["target_table"] in tables
        ]
    result["schema_context"] = snapshot
    # The same inferred profiles also live in the catalog; do not send two copies.
    snapshot["inferred_relations"] = []
    snapshot["metadata"]["inferred_relation_evidence_in_catalog"] = True
    updates = {"path_candidates": paths}
    updates["json_structure_evidence"] = [
        item
        for item in catalog.json_structure_evidence
        if item.get("source_table") in tables
    ]
    for field in ("table_evidence", "timestamp_evidence", "source_keys"):
        updates[field] = [
            item for item in getattr(catalog, field) if item.source_table in tables
        ]
    for field in ("foreign_key_edges", "cardinalities"):
        updates[field] = [
            item
            for item in getattr(catalog, field)
            if item.source_table in tables and item.target_table in tables
        ]
    needed_cardinalities = {
        edge.cardinality_evidence_id for edge in updates["foreign_key_edges"]
    } | {step.cardinality_evidence_id for path in paths for step in path.steps}
    updates["cardinalities"] = [
        item
        for item in updates["cardinalities"]
        if item.evidence_id in needed_cardinalities
    ]
    eligible = []
    hypotheses = []
    for relation in catalog.inferred_relations:
        if relation.source_table not in tables or relation.target_table not in tables:
            continue
        (eligible if relation.automatic_path_eligible else hypotheses).append(relation)
    hypotheses.sort(
        key=lambda relation: (
            -relation.value_inclusion_ratio,
            -int(relation.target_unique),
            relation.evidence_id,
        )
    )
    updates["inferred_relations"] = eligible + hypotheses[:12]
    result["schema_evidence_catalog"] = catalog.model_copy(update=updates)
    result["context_view"] = {
        "complete_artifacts_persisted": True,
        "all_table_names": schema.table_names,
        "included_tables": sorted(tables),
        "sample_rows_per_table": 3,
        "path_candidates_shown": len(paths),
        "path_candidates_total": len(catalog.path_candidates),
        "weak_relation_hypotheses_shown": min(len(hypotheses), 12),
        "weak_relation_hypotheses_omitted": max(0, len(hypotheses) - 12),
        "note": "Cite supplied IDs; request typed evidence for unresolved questions.",
    }
    return result


def focused_patch_payload(payload: dict, stage: str) -> dict:
    """Give bounded patch tasks one canonical component view plus an inventory.

    Schema definitions, catalog evidence and pending work are intentionally not
    truncated here. Only unrelated component bodies are omitted; their exact
    keys remain visible and the controller preserves the original values.
    """
    components = payload.get("current_components")
    is_revision = payload.get("task") == "targeted_blueprint_evidence_revision"
    is_repair = stage == "agent_5_validation_repair" and isinstance(components, dict)
    if not isinstance(components, dict) or not (is_revision or is_repair):
        return payload
    result = deepcopy(payload)
    focus = set()
    bundle = payload.get("new_evidence_bundle", {})
    if isinstance(bundle, dict):
        for item in bundle.get("items", []):
            focus.update(item.get("tables", []))
    for item in payload.get("coverage_decision_work", {}).get("items", []):
        if item.get("source"):
            focus.add(item["source"].split(".", 1)[0])
        focus.update(item[k] for k in ("source_table", "target_table") if item.get(k))
    for item in payload.get("o2o_decision_work", {}).get("items", []):
        focus.update(item[k] for k in ("source_table", "target_table") if item.get(k))
    affected = set()
    affected.update(
        item["component_key"]
        for item in payload.get("qualifier_decision_work", {}).get("items", [])
        if item.get("component_key") in components
    )
    for issue in payload.get("validation_issues", []):
        affected.update(issue.get("affected_mapping_ids", []))
        observed = issue.get("observed")
        if isinstance(observed, dict):
            if observed.get("source_table"):
                focus.add(observed["source_table"])
            for item in observed.get("items", []):
                if item.get("source"):
                    focus.add(item["source"].split(".", 1)[0])
                focus.update(
                    item[k] for k in ("source_table", "target_table") if item.get(k)
                )
    focus_events = {
        value["event_type"]
        for key, value in components.items()
        if key.startswith("event:") and value.get("source_table") in focus
    }
    selected = set()
    aliases = {
        "event_mapping": "event",
        "object_mapping": "object",
        "join_path": "join",
        "attribute_mapping": "attribute",
        "event_object_mapping": "e2o",
        "event_to_object_mapping": "e2o",
        "object_object_mapping": "o2o",
        "object_to_object_mapping": "o2o",
    }
    affected = {
        aliases.get(key.partition(":")[0], key.partition(":")[0])
        + ":"
        + key.partition(":")[2]
        for key in affected
    }
    # Relation revisions need the existing operators, including parallel mappings
    # of the same endpoints from other sources. An identity-only inventory cannot
    # tell the model whether an addition would duplicate or extend a relation.
    relation_pairs = {
        frozenset((value.get("source_object_type"), value.get("target_object_type")))
        for key, value in components.items()
        if key.startswith("o2o:")
        and (key in affected or _relation_context_tables(value, components) & focus)
    }
    for item in payload.get("o2o_decision_work", {}).get("items", []):
        endpoints = {
            side.get("side"): {
                obj["object_type"] for obj in side.get("objects", [])
                if obj.get("object_type")
            }
            for side in item.get("existing_endpoint_candidates", [])
        }
        relation_pairs.update(
            frozenset((source, target))
            for source in endpoints.get("source", set())
            for target in endpoints.get("target", set())
        )
    for key, value in components.items():
        kind = key.partition(":")[0]
        if (
            not focus
            or key in affected
            or kind
            in {
                "scope",
                "object",
                "join",
                "filter",
                "assumption",
                "uncertainty",
                "identity_rule",
            }
            or isinstance(value, dict)
            and value.get("event_type") in focus_events
            or isinstance(value, dict)
            and value.get("target_type") in focus_events
            or kind == "coverage_decision"
            and any(table in value.get("item_id", "") for table in focus)
            or kind == "o2o"
            and frozenset((
                value.get("source_object_type"), value.get("target_object_type"),
            ))
            in relation_pairs
        ):
            selected.add(key)
    # Dependency closure: an identity rule or focused E2O/attribute may refer to
    # event definitions outside the initially observed tables. Keep those exact
    # definitions rather than making the model infer or reconstruct them.
    dependencies = set(focus_events)
    for key in selected:
        value = components[key]
        if isinstance(value, dict):
            dependencies.update(value.get("event_types", []))
            if value.get("event_type"):
                dependencies.add(value["event_type"])
    selected.update(
        "event:" + name for name in dependencies if "event:" + name in components
    )
    omitted = sorted(set(components) - selected)
    result["current_components"] = {key: components[key] for key in sorted(selected)}
    result["component_context"] = {
        "focus_tables": sorted(focus),
        "all_component_keys": sorted(components),
        "omitted_component_inventory": {
            key: _component_identity(components[key]) for key in omitted
        },
        "full_definitions_shown": len(selected),
        "definitions_omitted": len(omitted),
        "instructions": (
            "Only current_components supplies full editable definitions. Unshown "
            "component values remain unchanged in the controller. Do not replace "
            "or remove unshown definitions. An inventory entry is not source evidence. "
            "Return a focused patch; do not regenerate preserved components. "
            "A distinct E2O/O2O source operator or role may be added for existing "
            "endpoint types; do not duplicate an existing operator. The controller "
            "assigns parallel relation component keys. Do not invent replacement "
            "keys or overwrite one source to represent another."
        ),
    }
    # In A5 the complete blueprint and keyed components encoded the same facts
    # twice. The latter is authoritative for patch identity; keep process/scope
    # metadata and explicitly state where the existing definitions are found.
    original_blueprint = result.get("extraction_blueprint")
    if isinstance(original_blueprint, dict) and _blueprint_matches_components(
        original_blueprint, components
    ):
        result["extraction_blueprint"] = {
            "target_process": original_blueprint.get("target_process"),
            "extraction_scope": original_blueprint.get("extraction_scope"),
            "component_definitions_in": "current_components",
            "preserved_inventory_in": "component_context.omitted_component_inventory",
        }
    return result


def _relation_context_tables(value, components):
    from app.validation.expression_joins import value_references

    tables = set()
    for field in ("relation_source", "json_relation_source"):
        source = value.get(field) or {}
        if source.get("source_table"):
            tables.add(source["source_table"])
    for field in ("source_object_id_expression", "target_object_id_expression"):
        tables.update(table for table, _ in value_references(value.get(field)))
    path = components.get("join:" + (value.get("join_path") or ""), {})
    if path.get("base_table"):
        tables.add(path["base_table"])
    tables.update(step["table"] for step in path.get("joins", []) if step.get("table"))
    return tables


def _blueprint_matches_components(blueprint, components):
    from app.evidence.agent3_loop import _component_payloads
    from app.evidence.models import PartialBlueprintProposal

    try:
        return (
            _component_payloads(PartialBlueprintProposal.model_validate(blueprint))
            == components
        )
    except (ValueError, TypeError):
        return False


def _component_identity(value):
    if not isinstance(value, dict):
        return {"value_type": type(value).__name__}
    fields = (
        "object_type",
        "event_type",
        "source_object_type",
        "target_object_type",
        "source_table",
        "target_scope",
        "target_type",
        "attribute_name",
        "name",
        "item_id",
    )
    return {key: value[key] for key in fields if key in value}


def intern_prompt_context(payload: dict) -> dict:
    """Lossless shared-value encoding of repeated large subtrees and strings.

    A canonical definition replaces repeated schemas/profiles/issues, never a
    fact or identifier. The saved input snapshot stays complete. Refuse inputs
    already containing the reserved marker so source JSON cannot impersonate it.
    """
    marker = "$context_ref"
    if any(key in payload for key in ("shared_context", "shared_context_note")):
        return payload

    counts = {}
    bodies = {}

    def canonical(value):
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )

    def collect(value):
        if isinstance(value, dict):
            if marker in value:
                raise ValueError(
                    "Reserved prompt marker already occurs in source context."
                )
            for child in value.values():
                collect(child)
        elif isinstance(value, list):
            for child in value:
                collect(child)
        elif not isinstance(value, str) or len(value) < 256:
            return
        serialized = canonical(value)
        if len(serialized) >= 256:
            counts[serialized] = counts.get(serialized, 0) + 1
            bodies[serialized] = value

    try:
        collect(payload)
    except ValueError:
        return payload
    repeated = {
        serialized: "ctx-" + hashlib.sha256(serialized.encode()).hexdigest()[:16]
        for serialized, count in counts.items()
        if count > 1 and (count - 1) * len(serialized) - count * 48 > 128
    }
    if not repeated:
        return payload

    def render(*, share_strings):
        shared = {}

        def encode(value, *, definition=False):
            if not isinstance(value, (dict, list, str)) or (
                isinstance(value, str) and (not share_strings or len(value) < 256)
            ):
                return value
            serialized = canonical(value)
            ref = repeated.get(serialized)
            if ref is not None and not definition:
                if ref not in shared:
                    shared[ref] = encode(bodies[serialized], definition=True)
                return {marker: ref}
            if isinstance(value, dict):
                return {key: encode(child) for key, child in value.items()}
            if isinstance(value, list):
                return [encode(child) for child in value]
            return value

        result = encode(payload)
        result["shared_context"] = shared
        string_note = (
            "Definitions may be objects, lists or strings; expand strings verbatim, "
            "including SQL, whitespace and escapes. "
            if any(isinstance(value, str) for value in shared.values())
            else ""
        )
        result["shared_context_note"] = (
            "Resolve every object containing only $context_ref using its exact key "
            "in shared_context, recursively. This is lossless encoding of repeated "
            "input values, not missing evidence. "
            "All mapping/evidence IDs stay original. "
            + string_note
            + "Return ordinary response-schema JSON values, never $context_ref markers."
        )
        return result

    # A string repeated inside a shared parent may occur only once in the final
    # wire representation. Keep the established container-only encoding whenever
    # the extra references and decoding note would outweigh their actual saving.
    result = render(share_strings=False)
    if any(isinstance(bodies[serialized], str) for serialized in repeated):
        with_strings = render(share_strings=True)
        if len(canonical(with_strings)) < len(canonical(result)):
            result = with_strings
    return result if len(canonical(result)) < len(canonical(payload)) else payload


def pack_prompt_records(payload: dict) -> dict:
    """Losslessly encode homogeneous descriptor lists with one field-name row."""
    fields_marker, rows_marker = "$record_fields", "$record_rows"

    def contains_marker(value):
        if isinstance(value, dict):
            return (
                fields_marker in value
                or rows_marker in value
                or any(contains_marker(child) for child in value.values())
            )
        if isinstance(value, list):
            return any(contains_marker(child) for child in value)
        return False

    if "record_context_note" in payload or contains_marker(payload):
        return payload
    encoded = 0

    def pack(value):
        nonlocal encoded
        if isinstance(value, dict):
            return {key: pack(child) for key, child in value.items()}
        if not isinstance(value, list):
            return value
        if len(value) >= 8 and all(isinstance(row, dict) for row in value):
            fields = sorted(value[0])
            if fields and all(set(row) == set(fields) for row in value):
                table = {
                    fields_marker: fields,
                    rows_marker: [
                        [pack(row[field]) for field in fields] for row in value
                    ],
                }
                if len(json.dumps(table, separators=(",", ":"))) < len(
                    json.dumps(value, separators=(",", ":"))
                ):
                    encoded += 1
                    return table
        return [pack(child) for child in value]

    result = pack(payload)
    if not encoded:
        return payload
    result["record_context_note"] = (
        "Objects with $record_fields and $record_rows encode a list of ordinary "
        "records. Each row's values correspond exactly, in order, to $record_fields. "
        "Decode recursively; no table, column, occupancy, key, or evidence ID was "
        "removed. Empty/null values retain their source meaning. Return ordinary "
        "response-schema JSON, not record-table or context-ref markers."
    )
    return result if len(json.dumps(result)) < len(json.dumps(payload)) else payload
