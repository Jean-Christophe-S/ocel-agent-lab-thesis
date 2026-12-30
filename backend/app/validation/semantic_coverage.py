"""Scope-relative source accounting, never a ground-truth accuracy score."""

from collections import Counter

from app.domain.models import ValidationIssue
from app.validation.expression_joins import qualified_references, value_references
from app.validation.o2o_endpoints import schema_foreign_keys
from app.validation.o2o_inventory_state import current_o2o_candidate_inventory
from app.validation.reference_identity import identity_observation


def _typed_relation_sources(schema, blueprint):
    """Inspect explicit operator inputs without acquiring or certifying evidence."""
    sources = []
    tables = {table.name: table for table in schema.tables}
    for mapping in blueprint.object_to_object_mappings:
        recipe = getattr(mapping, "relation_source", None)
        if recipe is None:
            continue

        def get(key, recipe=recipe):
            return (
                recipe.get(key)
                if isinstance(recipe, dict)
                else getattr(recipe, key, None)
            )

        from app.validation.explicit_o2o import (
            explicit_endpoint_columns,
            explicit_expressions_match,
        )

        table = get("source_table")
        inspected = tables.get(table)
        if inspected is None:
            continue
        source_columns, target_columns = explicit_endpoint_columns(recipe)
        exact = explicit_expressions_match(mapping)
        columns = {column.name for column in inspected.columns}
        if (not set(source_columns + target_columns) <= columns
                or not exact or mapping.join_path is not None):
            continue
        source_column = ",".join(source_columns)
        target_column = ",".join(target_columns)
        sources.append(
            {
                "mapping": mapping,
                "source_table": table,
                "source_column": source_column,
                "target_column": target_column,
                "source_columns": source_columns,
                "target_columns": target_columns,
                "evidence_references": get("evidence_references") or [],
                "row_count": inspected.row_count,
            }
        )
    return sources


def source_coverage(schema, blueprint, selection=None):
    from app.validation.schema_evidence import _timestamp_evidence

    scope = (
        set(selection.selected_candidate.relevant_tables)
        if selection
        else {
            m.source_table
            for m in [*blueprint.object_mappings, *blueprint.event_mappings]
        }
    )
    relation_sources = _typed_relation_sources(schema, blueprint)
    # The operator explicitly uses its inspected source, even if it creates no
    # object/event type for this table. This is plan use, not source-row recall.
    relation_source_tables = {source["source_table"] for source in relation_sources}
    json_relation_sources = [
        mapping.json_relation_source
        for mapping in blueprint.object_to_object_mappings
        if mapping.json_relation_source is not None
    ]
    relation_source_tables.update(s.source_table for s in json_relation_sources)
    scope.update(relation_source_tables)
    relation_source_values = {
        (source["source_table"], column)
        for source in relation_sources
        for column in source["source_columns"] + source["target_columns"]
    }
    relation_source_values.update(
        (source.source_table, source.json_column) for source in json_relation_sources
    )

    def refs(expression):
        return set(qualified_references(expression or ""))

    attribute_refs = set().union(
        *(
            set(value_references(m.source_expression))
            for m in blueprint.attribute_mappings
        )
    )
    event_refs = set().union(
        *(refs(m.timestamp_expression) for m in blueprint.event_mappings)
    )
    activity_values = set().union(
        *(
            set(value_references(m.activity_expression))
            for m in blueprint.event_mappings
        )
    )
    value_bindings = {}
    for mapping in blueprint.event_mappings:
        for role, expression, destination in (
            ("timestamp", mapping.timestamp_expression, "events.timestamp"),
            ("activity", mapping.activity_expression, "events.activity"),
        ):
            for table, column in refs(expression):
                value_bindings.setdefault(table, []).append(
                    {
                        "role": role,
                        "destination": destination,
                        "event_type": mapping.event_type,
                        "source_column": table + "." + column,
                        "value_contribution": (table, column)
                        in value_references(expression),
                    }
                )
    for mapping in blueprint.attribute_mappings:
        for role, expression in (
            ("attribute", mapping.source_expression),
            ("attribute_time", mapping.attribute_time_expression),
        ):
            for table, column in refs(expression):
                value_bindings.setdefault(table, []).append(
                    {
                        "role": role,
                        "destination": mapping.target_scope
                        + "."
                        + mapping.attribute_name,
                        "source_column": table + "." + column,
                        "value_contribution": (table, column)
                        in value_references(expression),
                    }
                )
    objects = {m.object_type: m for m in blueprint.object_mappings}
    events = {m.event_type: m for m in blueprint.event_mappings}
    decisions = {d.item_id: d for d in blueprint.coverage_decisions}
    used_tables = {
        m.source_table for m in [*blueprint.object_mappings, *blueprint.event_mappings]
    }
    used_tables.update(
        s.source_table for m in blueprint.object_mappings for s in m.reference_sources
    )
    used_tables.update(t for p in blueprint.join_paths for t in p.tables)
    mapped_tables = set(used_tables)
    used_tables.update(relation_source_tables)
    # A scalar value lookup uses its source without creating an object/event
    # mapping for that lookup table. Record this use separately from row coverage.
    used_tables.update(value_bindings)
    items = []

    def add(item_id, kind, mapped, detail):
        decision = decisions.get(item_id)
        items.append(
            {
                "item_id": item_id,
                "kind": kind,
                "status": "mapped"
                if mapped
                else decision.disposition
                if decision
                else "unresolved",
                "rationale": decision.rationale if decision else None,
                "evidence_references": decision.evidence_references if decision else [],
                "decision_basis": decision.basis if decision else None,
                **detail,
            }
        )

    for table in schema.tables:
        if table.name not in scope or table.row_count == 0:
            continue
        times = {e.timestamp_column: e for e in _timestamp_evidence(table)}
        # Account for whole selected sources before checking familiar columns.
        add(
            "table:" + table.name,
            "table",
            table.name in used_tables,
            {
                "source": table.name,
                "occupancy": table.metadata.get("occupancy", "unknown"),
                "usage_basis": "mapping_or_join"
                if table.name in mapped_tables
                else "object_reference_source"
                if table.name in relation_source_tables
                else "value_binding"
                if table.name in value_bindings
                else None,
                "value_bindings": value_bindings.get(table.name, []),
            },
        )
        for profile in table.metadata.get("json_structure_profiles", []):
            for family in profile.get("reference_family_hypotheses", []):
                path, prefix = family["array_path"], family["value_prefix"]
                mapped = any(
                    s.source_table == table.name
                    and s.json_column == profile["column"]
                    and s.array_path == path
                    and (s.value_prefix is None or prefix.startswith(s.value_prefix))
                    for m in blueprint.object_mappings
                    for s in m.reference_sources
                )
                identity = identity_observation(profile, family)
                item_id = f"reference:{table.name}.{profile['column']}:{path}:{prefix}"
                decision = decisions.get(item_id)
                identity_pending = bool(
                    not mapped
                    and identity["literal_identity_candidate"]
                    and decision
                    and (
                        decision.basis
                        in {
                            None,
                            "business_meaning_unverified",
                            "no_event_clock",
                            *(
                                {"insufficient_identity_evidence"}
                                if identity["focused_probe_completed"]
                                else set()
                            ),
                        }
                        or (
                            decision.disposition == "unresolved"
                            and decision.basis == "other"
                        )
                    )
                    and (
                        decision.disposition == "unresolved"
                        or decision.basis is not None
                    )
                )
                needs_focused_probe = bool(
                    not mapped
                    and identity["sample_ids"]
                    and identity["reference_context_hint"]
                    and not identity["literal_identity_candidate"]
                    and not identity["focused_probe_completed"]
                    and decision
                    and decision.basis == "insufficient_identity_evidence"
                )
                add(
                    item_id,
                    "reference",
                    mapped,
                    {
                        "source": table.name + "." + profile["column"],
                        "array_path": path,
                        "value_prefix": prefix,
                        "evidence_id": profile.get("evidence_id"),
                        "identity_observation": identity,
                        "needs_identity_decision": identity_pending,
                        "needs_focused_identity_probe": needs_focused_probe,
                        "interpretation": (
                            "Sampled literal identity family; business meaning is "
                            "a separate question. Objects do not need event clocks."
                        ),
                    },
                )
                if identity_pending or needs_focused_probe:
                    # A missing business label/clock does not settle identity.
                    # Preserve the decision as evidence, without closing the work.
                    items[-1]["declared_disposition"] = decision.disposition
                    items[-1]["status"] = "unresolved"
                # Creating a reference object does not also connect the source
                # event to it. Account for that independent extraction decision.
                for obj in blueprint.object_mappings:
                    supported_source = any(
                        s.source_table == table.name
                        and s.json_column == profile["column"]
                        and s.array_path == path
                        and (
                            s.value_prefix is None or prefix.startswith(s.value_prefix)
                        )
                        for s in obj.reference_sources
                    )
                    if not supported_source:
                        continue
                    for event in blueprint.event_mappings:
                        if event.source_table != table.name:
                            continue
                        linked = any(
                            m.event_type == event.event_type
                            and m.object_type == obj.object_type
                            and m.object_id_expression
                            == f"{table.name}.{profile['column']}"
                            and m.join_path is None
                            for m in blueprint.event_to_object_mappings
                        )
                        add(
                            f"reference_link:{table.name}.{profile['column']}:"
                            f"{path}:{prefix}:{event.event_type}:{obj.object_type}",
                            "relation",
                            linked,
                            {
                                "source": table.name + "." + profile["column"],
                                "array_path": path,
                                "value_prefix": prefix,
                                "event_type": event.event_type,
                                "object_type": obj.object_type,
                                "evidence_id": profile.get("evidence_id"),
                                "basis": "observed_embedded_reference",
                                "representation": "represented_via_events"
                                if linked
                                else "unresolved",
                                "representation_kinds": ["represented_via_events"]
                                if linked
                                else [],
                            },
                        )
        for column in table.columns:
            ref = (table.name, column.name)
            if column.name in times:
                add(
                    "event:" + table.name + "." + column.name,
                    "event",
                    ref in event_refs,
                    {
                        "source": table.name + "." + column.name,
                        "evidence_id": times[column.name].evidence_id,
                    },
                )
            elif not column.is_primary_key or len(table.primary_key) > 1:
                add(
                    "attribute:" + table.name + "." + column.name,
                    "attribute",
                    ref in attribute_refs
                    or ref in activity_values
                    or ref in relation_source_values,
                    {
                        "source": table.name + "." + column.name,
                        "data_type": column.data_type,
                        "composite_key_component": column.is_primary_key,
                        "source_has_composite_key": len(table.primary_key) > 1,
                        "evidence_id": f"column:{table.name}.{column.name}",
                        "value_binding_roles": [
                            role
                            for role, included in [
                                ("activity", ref in activity_values),
                                ("object_reference", ref in relation_source_values),
                            ]
                            if included
                        ],
                        "interpretation": (
                            "Source value supplies an explicit O2O endpoint; it "
                            "is not a separately exported attribute."
                            if ref in relation_source_values
                            and ref not in attribute_refs
                            else "Source value contributes to events.activity; it is "
                            "not a separately exported attribute."
                            if ref in activity_values and ref not in attribute_refs
                            else "Composite identity component; its typed value "
                            "still needs a separate payload or identity-only decision."
                            if column.is_primary_key
                            else "Source attribute/value candidate."
                        ),
                    },
                )
    relations = [
        *schema_foreign_keys(schema),
        *[r for r in schema.inferred_relations if r.automatic_path_eligible],
    ]
    seen = set()
    for relation in relations:
        if not {relation.source_table, relation.target_table} <= scope:
            continue
        left = {(relation.source_table, c) for c in relation.source_columns}
        right = {(relation.target_table, c) for c in relation.target_columns}
        key = (
            "relation:"
            + ",".join(t + "." + c for t, c in sorted(left))
            + "->"
            + ",".join(t + "." + c for t, c in sorted(right))
        )
        if key in seen:
            continue
        seen.add(key)
        direct_o2o = False
        represented_via_events = False
        for mapping in blueprint.object_to_object_mappings:
            source, target = (
                objects.get(mapping.source_object_type),
                objects.get(mapping.target_object_type),
            )
            if source is None or target is None:
                continue
            used = refs(mapping.source_object_id_expression) | refs(
                mapping.target_object_id_expression
            )
            path = next(
                (p for p in blueprint.join_paths if p.name == mapping.join_path), None
            )
            if path:
                used |= set().union(*(refs(j.condition) for j in path.joins))
            if (
                source.source_table == relation.source_table
                and target.source_table == relation.target_table
                and left <= used
            ):
                direct_o2o = True
            if (
                source.source_table == relation.target_table
                and target.source_table == relation.source_table
                and left <= used
                and right <= used
            ):
                direct_o2o = True
        for mapping in blueprint.event_to_object_mappings:
            event, target = (
                events.get(mapping.event_type),
                objects.get(mapping.object_type),
            )
            if event is None or target is None:
                continue
            used = refs(mapping.object_id_expression)
            path = next(
                (p for p in blueprint.join_paths if p.name == mapping.join_path), None
            )
            if path:
                used |= set().union(*(refs(j.condition) for j in path.joins))
            if (
                event.source_table == relation.source_table
                and target.source_table == relation.target_table
                and left <= used
            ):
                represented_via_events = True
            if (
                path
                and target.source_table == relation.target_table
                and left <= used
                and right <= used
            ):
                represented_via_events = True
            if (
                path
                and target.source_table == relation.target_table
                and relation.source_table in path.tables
                and left <= refs(mapping.object_id_expression)
                and right <= refs(target.object_id_expression)
            ):
                # A canonical event can retain a secondary source's FK value
                # without joining the object table or exporting another event.
                represented_via_events = True
        mapped = direct_o2o or represented_via_events
        add(
            key,
            "relation",
            mapped,
            {
                "source": ", ".join(
                    relation.source_table + "." + column
                    for column in relation.source_columns
                )
                + " → "
                + ", ".join(
                    relation.target_table + "." + column
                    for column in relation.target_columns
                ),
                "source_table": relation.source_table,
                "target_table": relation.target_table,
                "source_columns": relation.source_columns,
                "target_columns": relation.target_columns,
                "basis": "inferred" if hasattr(relation, "confidence") else "declared",
                "representation": "direct_o2o"
                if direct_o2o
                else "represented_via_events"
                if represented_via_events
                else "unresolved",
                "representation_kinds": [
                    name
                    for name, present in [
                        ("direct_o2o", direct_o2o),
                        ("represented_via_events", represented_via_events),
                    ]
                    if present
                ],
            },
        )
        decision = decisions.get(key)
        if (
            not mapped
            and decision
            and decision.basis
            in {
                "no_event_clock",
                "insufficient_identity_evidence",
            }
        ):
            # These reasons can defer an event, but cannot settle a source FK.
            items[-1]["declared_disposition"] = decision.disposition
            items[-1]["status"] = "unresolved"
            items[-1]["needs_association_decision"] = True
            items[-1]["interpretation"] = (
                "Object association remains independent of event clock decoding "
                "or duplicate occurrence representation."
            )
    # The independent observation is the stable coverage item. An authored
    # scalar operator using that exact recipe is its mapping provenance, not
    # another discovered source relationship. Preserve the candidate decision ID.
    inventory = current_o2o_candidate_inventory(schema, scope_tables=scope)
    scalar_inventory_recipes = {
        (
            candidate["source_table"],
            frozenset([candidate["source_columns"][0], candidate["target_columns"][0]]),
        )
        for candidate in inventory["items"]
        if candidate["kind"] == "scalar_pair"
    }
    for source in relation_sources:
        if source["row_count"] == 0:
            continue
        if (
            source["source_table"],
            frozenset([source["source_column"], source["target_column"]]),
        ) in scalar_inventory_recipes:
            continue
        mapping = source["mapping"]
        left = source["source_table"] + "." + source["source_column"]
        right = source["source_table"] + "." + source["target_column"]
        item_id = (
            f"relation_source:{left}->{right}:{mapping.source_object_type}:"
            f"{mapping.target_object_type}:{mapping.qualifier}"
        )
        if item_id in seen:
            continue
        seen.add(item_id)
        add(
            item_id,
            "relation",
            True,
            {
                "source": left + " → " + right,
                "source_table": source["source_table"],
                "target_table": source["source_table"],
                "source_columns": source["source_columns"],
                "target_columns": source["target_columns"],
                "source_object_type": mapping.source_object_type,
                "target_object_type": mapping.target_object_type,
                "qualifier": mapping.qualifier,
                "basis": "typed_relation_source",
                "representation": "direct_o2o",
                "representation_kinds": ["direct_o2o"],
                "evidence_references": source["evidence_references"],
                "source_row_count": source["row_count"],
                "interpretation": (
                    "Explicit relation-source mapping; this does not establish "
                    "exported pair counts, full row coverage or business meaning."
                ),
            },
        )
    # Discover prospective relations independently of the mappings A3 happened
    # to produce. A bridge table cannot disappear merely because it contains no
    # event clock or object row mapping. Samples propose work, not business facts.
    for candidate in inventory["items"]:
        item_id = candidate["item_id"]
        if item_id in seen:
            continue
        seen.add(item_id)
        represented = False
        authored_sources = []
        if candidate["kind"] == "scalar_pair":
            table = candidate["source_table"]
            pair = {candidate["source_columns"][0], candidate["target_columns"][0]}
            authored_sources = [
                source
                for source in relation_sources
                if source["source_table"] == table
                and {source["source_column"], source["target_column"]} == pair
            ]
            represented = bool(authored_sources)
        elif candidate["kind"] == "json_family_pair":
            represented = any(
                recipe.source_table == candidate["source_table"]
                and recipe.json_column == candidate["source_columns"][0]
                and recipe.array_path == candidate.get("array_path", "$")
                and {recipe.source_prefix, recipe.target_prefix}
                == {candidate["source_prefix"], candidate["target_prefix"]}
                for recipe in json_relation_sources
            )
        detail = {
            key: value
            for key, value in candidate.items()
            if key not in {"item_id", "kind", "status", "evidence_references"}
        }
        detail.update(
            inventory_kind=candidate["kind"],
            source=candidate["source_table"]
            + "."
            + ",".join(candidate.get("source_columns", [])),
            evidence_references=candidate["evidence_references"],
            representation="direct_o2o" if represented else "unresolved",
            representation_kinds=["direct_o2o"] if represented else [],
        )
        if candidate["kind"] == "scalar_pair":
            detail["authored_relation_source_provenance"] = [
                {
                    "source_object_type": source["mapping"].source_object_type,
                    "target_object_type": source["mapping"].target_object_type,
                    "qualifier": source["mapping"].qualifier,
                    "source_column": source["source_column"],
                    "target_column": source["target_column"],
                }
                for source in authored_sources
            ]
        add(item_id, "relation", represented, detail)
    counts = {
        kind: dict(Counter(i["status"] for i in items if i["kind"] == kind))
        for kind in ["event", "attribute", "relation", "table", "reference"]
    }
    unknown = sorted(set(decisions) - {i["item_id"] for i in items})
    controller = schema.metadata.get("source_reference_o2o_audit")
    controller_summary = {}
    if isinstance(controller, dict):
        policy_version = controller.get("policy_version")
        controller_summary = {
            "policy_version": policy_version
            if isinstance(policy_version, str) and len(policy_version) <= 128
            else None,
            "counts": {
                key: controller[key]
                for key in [
                    "considered_key_count",
                    "added_mapping_count",
                    "represented_key_count",
                    "deferred_key_count",
                ]
                if type(controller.get(key)) is int and controller[key] >= 0
            },
        }
    return {
        "scope_tables": sorted(scope),
        "items": items,
        "counts": counts,
        "o2o_inventory_summary": {
            key: inventory[key]
            for key in (
                "policy_version",
                "candidate_total_count",
                "returned_candidate_count",
                "truncated_candidate_count",
                "complete",
                "deferred_sources",
            )
        },
        "relation_representation_counts": dict(
            Counter(
                item["representation"]
                for item in items
                if item["kind"] == "relation" and "representation" in item
            )
        ),
        **(
            {"source_reference_o2o_summary": controller_summary}
            if controller_summary
            else {}
        ),
        "unknown_decision_ids": unknown,
        "accounting_status": "partial"
        if any(i["status"] == "unresolved" for i in items)
        else "accounted",
        "semantic_correctness": "not_established_by_source_accounting",
        "reference_identity_summary": {
            "reference_object_mapping_count": sum(
                bool(o.reference_sources) for o in objects.values()
            ),
            "unverified_semantic_mapping_count": sum(
                bool(o.reference_sources)
                and o.reference_semantic_status != "source_grounded"
                for o in objects.values()
            ),
            "unverified_object_types": [
                o.object_type
                for o in objects.values()
                if o.reference_sources
                and o.reference_semantic_status != "source_grounded"
            ],
            "interpretation": (
                "Reference mappings preserve literal source identities. Their "
                "business-type interpretation may remain unverified; source_grounded "
                "is a declared interpretation, not a ground-truth accuracy score."
            ),
        },
        "interpretation": (
            "Source accounting within selected scope; mapped is not proof "
            "of semantic correctness. Exclusions are separate from mapped coverage."
        ),
    }


def event_payload_items(report, proposal):
    """Undecided values of mapped event sources; identity is not payload binding."""
    event_tables = {m.source_table for m in proposal.event_mappings}
    return [
        item
        for item in report["items"]
        if item["kind"] == "attribute"
        and item.get("source_has_composite_key")
        and item["source"].partition(".")[0] in event_tables
        and item["status"] == "unresolved"
        and not item.get("rationale")
    ]


def coverage_issues(report, *, item_limit: int | None = 50):
    issues = []
    for kind in ["attribute", "relation", "event", "table", "reference"]:
        missing = [
            i
            for i in report["items"]
            if i["kind"] == kind and i["status"] == "unresolved"
        ]
        if not missing:
            continue
        repairable = True
        issues.append(
            ValidationIssue(
                issue_id="semantic-coverage-" + kind,
                code="semantic_" + kind + "_unaccounted",
                category="blueprint_consistency_validation",
                severity="warning",
                stage="agent3_blueprint",
                message=f"{len(missing)} source {kind} items remain unaccounted "
                "for within scope.",
                location="semantic_coverage",
                affected_artifact="extraction_blueprint",
                observed={
                    "items": missing[:item_limit],
                    "total": len(missing),
                    "unresolved_item_ids": [i["item_id"] for i in missing],
                    "mapped_item_ids": [
                        i["item_id"]
                        for i in report["items"]
                        if i["kind"] == kind and i["status"] == "mapped"
                    ],
                },
                expected=(
                    "Map supported facts or document a reviewed exclusion; "
                    "do not force irrelevant mappings."
                ),
                likely_root_cause="agent3_mapping" if repairable else "ambiguous",
                suggested_repair_target="agent3_blueprint"
                if repairable
                else "human_review",
                supported_repair_strategies=["targeted_llm_patch", "human_review"]
                if repairable
                else ["human_review"],
                evidence=[
                    {
                        "evidence_type": "source_schema",
                        "source_artifact": "schema_context",
                        "value": {
                            "items": missing[:item_limit],
                            "confidence": "medium",
                        },
                    }
                ],
                blocking=False,
            )
        )
    if report["unknown_decision_ids"]:
        issues.append(
            ValidationIssue(
                issue_id="unknown-coverage-decisions",
                code="unknown_coverage_decisions",
                category="blueprint_consistency_validation",
                severity="warning",
                message="Coverage decisions reference unknown or out-of-scope items.",
                blocking=False,
            )
        )
    return issues
