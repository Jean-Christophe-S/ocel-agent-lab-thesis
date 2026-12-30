"""Independent, bounded relation work; observations do not certify semantics."""

from app.validation.expression_joins import value_references


def o2o_decision_work(
    schema,
    proposal,
    selection=None,
    *,
    active_item_ids=None,
    maximum_items=24,
    include_excluded=False,
):
    """Expose omitted source relations even when A3 authored no O2O mappings.

    The source inventory is built independently of the draft. This helper only
    annotates existing inspected observations and identities; it never queries,
    adds mappings, or reads an evaluation reference.
    """
    from app.validation.o2o_inventory_state import current_o2o_candidate_inventory
    from app.validation.semantic_coverage import source_coverage

    scope = (
        set(selection.selected_candidate.relevant_tables)
        if selection
        else {
            m.source_table
            for m in [*proposal.object_mappings, *proposal.event_mappings]
        }
    )
    scope.update(
        s.source_table
        for obj in proposal.object_mappings
        for s in obj.reference_sources
    )
    scope.update(
        m.relation_source.source_table
        for m in proposal.object_to_object_mappings
        if m.relation_source is not None
    )
    scope.update(
        m.json_relation_source.source_table
        for m in proposal.object_to_object_mappings
        if m.json_relation_source is not None
    )
    inventory = current_o2o_candidate_inventory(schema, scope_tables=scope)
    coverage = {
        item["item_id"]: item
        for item in source_coverage(schema, proposal, selection)["items"]
    }
    decisions = {item.item_id: item for item in proposal.coverage_decisions}
    items = []
    for candidate in inventory.get("items", []):
        if candidate.get("source_table") not in scope:
            continue
        if candidate.get("target_table") and candidate["target_table"] not in scope:
            continue
        item_id = candidate["item_id"]
        accounted = coverage.get(item_id, {})
        decision = decisions.get(item_id)
        status = accounted.get("status", "unresolved")
        # Legacy accounting may mark an FK "mapped" merely because both
        # endpoints participate in an event. That is a separate representation,
        # not an authored direct object relation; review the explicit source
        # reference once before accepting that weaker representation.
        representation = accounted.get("representation")
        endpoint_candidates = _endpoint_candidates(schema, proposal, candidate)
        authored_bindings = _authored_endpoint_binding_review(proposal, candidate)
        if (
            status == "mapped"
            and representation != "represented_via_events"
            and not authored_bindings["requires_review"]
        ):
            continue
        if (
            decision is not None
            and decision.disposition == "excluded"
            and decision.basis
            not in {
                "business_meaning_unverified",
                "no_event_clock",
            }
            and not include_excluded
            and not (active_item_ids is not None and item_id in active_item_ids)
            and not authored_bindings["requires_review"]
        ):
            # A concrete exclusion closes work. An unresolved draft decision is
            # not an investigation. The checkpoint prevents unchanged paid
            # interpretations and permits at most one changed-binding revisit.
            continue
        if active_item_ids is not None and item_id not in active_item_ids:
            continue
        from app.agents.o2o_recipes import json_co_reference_options

        items.append(
            {
                **candidate,
                "coverage_status": status,
                "existing_endpoint_candidates": endpoint_candidates,
                "authored_mapping_binding_review": authored_bindings,
                "endpoint_binding_signature": _endpoint_binding_signature(
                    proposal, endpoint_candidates, authored_bindings["checks"]
                ),
                "neutral_json_co_reference_options": json_co_reference_options(
                    candidate, endpoint_candidates, maximum_options=4
                )
                if candidate.get("kind") == "json_family_pair"
                else None,
                "row_identity_is_referenced_object_identity": False,
                "prior_decision": decision.model_dump(mode="json")
                if decision is not None
                else None,
            }
        )
    from app.agents.o2o_endpoint_closure import missing_endpoint_identity_work

    return {
        "method": "independent_o2o_review@1",
        "items": items[:maximum_items],
        "missing_endpoint_identity_work": missing_endpoint_identity_work(
            schema, proposal, selection, items[:maximum_items]
        ),
        "total_pending_count": len(items),
        "omitted_pending_count": max(0, len(items) - maximum_items),
        "inventory_complete": inventory.get("complete", False),
        "batch_is_complete_ledger": False,
        "schema_relation_hints": _schema_relationship_context(schema),
        "instructions": (
            "Review each supplied relation separately from event mapping. A row "
            "key identifies the relation/record row; it need not identify either "
            "referenced object. Bind both endpoint values to their exact existing "
            "object identity scopes, preserving source direction and role. "
            "An unknown business predicate does not prevent a checked literal "
            "source_reference relation with a source-field qualifier. Use the "
            "typed relation_source for a separate inspected scalar pair or "
            "complete ordered endpoint tuples. A tuple uses source_columns or "
            "target_columns instead of that side's singular field and the exact "
            "canonical typed key serialization matching its mapped object; cite "
            "every component. For existing complete json_array identities, use "
            "the explicit per-side source_tuple_encoding or target_tuple_encoding "
            "json_array and its exact ordered raw-column expression; absent "
            "encoding means typed_hex, not inferred compatibility. Never replace "
            "an identity tuple with a fragment or "
            "rewrite existing identities just to fit the operator. Use "
            "catalog-backed paths for checked key references. Do not substitute "
            "a bridge row's primary key for its referenced endpoints. Bounded "
            "matches propose identity checks, not proof of full-row coverage. "
            "For every item propose a grounded exact typed O2O mapping, explain "
            "with exact evidence why only event participation is established, or "
            "retain an unresolved coverage_decision naming the missing check. "
            "For a supplied neutral_json_co_reference_options option, proposal "
            "precedes full-source validation: the single-endpoint and complete "
            "membership gates run after proposal and before export. Pending "
            "checks are not passed proofs or negative evidence; do not demand "
            "an unavailable pre-proposal probe when the precise typed operator "
            "already supplies that downstream gate. Missing either family on a "
            "source row denotes an absent optional pair: the operator skips it "
            "with audit counts. Only emitted pair rows require exactly one "
            "distinct ID per family; multiple distinct IDs in either family "
            "anywhere remain blocking. Unknown business meaning "
            "or business direction alone does not invalidate neutral observed "
            "source co-reference. Actual binding ambiguity, a failed gate or "
            "unavailable source recipe still needs a permitted focused check "
            "or explicit abstention. Never "
            "turn an unordered JSON list or shared event into all-pairs O2O, "
            "invent a business label/direction, or fabricate objects solely to "
            "make a relation pass. No event clock is needed for static O2O."
        ),
        "semantic_correctness": "not_established_by_inventory_or_review",
    }


def _schema_relationship_context(schema):
    """Compact schema intent, kept outside factual extraction accounting."""
    from app.validation.schema_relation_hints import build_schema_relation_hints

    context = build_schema_relation_hints(schema, maximum_hints=80)
    fields = (
        "hint_id",
        "source_table",
        "source_columns",
        "target_table",
        "target_columns",
        "basis",
        "source_primary_key",
        "empty_schema_context",
        "ambiguous_target_tables",
        "alternative_endpoint_bindings",
        "role_alias_caution",
    )
    tables = set()
    hints = []
    for hint in context["hints"]:
        involved = {hint["source_table"], hint["target_table"]}
        if len(tables | involved) > 30:
            continue
        tables.update(involved)
        hints.append({field: hint[field] for field in fields if field in hint})
    return {
        "policy_version": context["policy_version"],
        "hints": hints,
        "total_hint_count": context["total_hint_count"],
        "returned_hint_count": len(hints),
        "truncated_hint_count": context["total_hint_count"] - len(hints),
        "maximum_context_tables": 30,
        "returned_context_table_count": len(tables),
        "search_complete": context["search_complete"],
        "context_only": True,
        "factual_relations_established": False,
        "extraction_scope_unchanged": True,
        "instructions": (
            "These schema hints can suggest source roles or composite identity "
            "contexts. Empty tables do not provide observed objects, events, "
            "relationships or join proof. Verify the hints against populated "
            "source identities; never instantiate them as facts or treat an "
            "equal local ordinal as a globally identified object."
        ),
    }


def _endpoint_candidates(schema, proposal, candidate):
    """Only source-bound exact observations; prefixes alone stay unverified."""
    observed = candidate.get("observed_pairs", [])
    sides = []
    for side in ("source", "target"):
        values = {
            pair.get(side + "_id")
            for pair in observed
            if isinstance(pair, dict) and pair.get(side + "_id") is not None
        }
        table = candidate.get(side + "_table") or candidate.get("source_table")
        columns = set(candidate.get(side + "_columns", []))
        matches = []
        for obj in proposal.object_mappings:
            reasons = []
            if not obj.reference_sources:
                bound = {
                    c
                    for t, c in value_references(obj.object_id_expression)
                    if t == obj.source_table
                }
                if obj.source_table == table and columns and columns == bound:
                    reasons.append("exact_inspected_identity_expression")
                if values and len(bound) == 1:
                    inspected = schema.get_table(obj.source_table)
                    for column in inspected.columns:
                        if column.name not in bound:
                            continue
                        samples = {
                            row.get(column.name) for row in inspected.sample_rows
                        }
                        overlap = values & samples
                        if overlap:
                            reasons.append("exact_bounded_identity_value_overlap")
            for source in obj.reference_sources:
                profiles = schema.get_table(source.source_table).metadata.get(
                    "json_structure_profiles", []
                )
                for profile in profiles:
                    if profile.get("column") != source.json_column:
                        continue
                    for family in profile.get("reference_family_hypotheses", []):
                        if (
                            family.get("array_path", "$") != source.array_path
                            or family.get("value_prefix") != source.value_prefix
                        ):
                            continue
                        overlap = values & set(family.get("sample_ids", []))
                        if overlap:
                            reasons.append("exact_bounded_reference_value_overlap")
            if reasons:
                matches.append(
                    {
                        "object_type": obj.object_type,
                        "basis": sorted(set(reasons)),
                        "object_id_expression": obj.object_id_expression,
                        "complete_endpoint_coverage_verified": False,
                    }
                )
        sides.append(
            {
                "side": side,
                "observed_values": sorted(values, key=str)[:4],
                "objects": matches[:8],
                "missing_binding": not matches,
            }
        )
    return sides


def _endpoint_binding_signature(proposal, endpoints, authored_checks=()):
    """Fingerprint only relevant identity foundations, not narrative changes."""
    from app.evidence.signatures import stable_signature

    sides = []
    for endpoint in endpoints:
        identities = []
        for match in endpoint.get("objects", []):
            for obj in proposal.object_mappings:
                if (
                    obj.object_type != match["object_type"]
                    or obj.object_id_expression != match["object_id_expression"]
                ):
                    continue
                identities.append(
                    {
                        "object_type": obj.object_type,
                        "source_table": obj.source_table,
                        "object_id_expression": obj.object_id_expression,
                        "namespace_id": obj.namespace_id,
                        "reference_sources": sorted(
                            [
                                {
                                    "source_table": source.source_table,
                                    "json_column": source.json_column,
                                    "array_path": source.array_path,
                                    "value_prefix": source.value_prefix,
                                }
                                for source in obj.reference_sources
                            ],
                            key=stable_signature,
                        ),
                        "reference_semantic_status": obj.reference_semantic_status,
                        "observed_match_basis": sorted(match.get("basis", [])),
                    }
                )
        sides.append(
            {
                "side": endpoint["side"],
                "identities": sorted(identities, key=stable_signature),
            }
        )
    fields = ("side", "authored_object_type", "declared_reference_prefixes", "status")
    return stable_signature(
        {
            "endpoints": sides,
            "authored_checks": sorted(
                [
                    {field: check[field] for field in fields}
                    for check in authored_checks
                ],
                key=stable_signature,
            ),
        }
    )


def _authored_endpoint_binding_review(proposal, candidate):
    """Known literal-family contradictions, not absence of bounded overlap."""
    objects = {obj.object_type: obj for obj in proposal.object_mappings}
    checks = []
    for mapping in proposal.object_to_object_mappings:
        scalar = mapping.relation_source
        json_source = mapping.json_relation_source
        fields = None
        if scalar is not None and candidate.get("kind") == "scalar_pair":
            left = candidate.get("source_columns", [])
            right = candidate.get("target_columns", [])
            if (
                scalar.source_table == candidate["source_table"]
                and len(left) == len(right) == 1
                and {scalar.source_column, scalar.target_column} == {left[0], right[0]}
                and mapping.source_object_id_expression.strip()
                == f"{scalar.source_table}.{scalar.source_column}"
                and mapping.target_object_id_expression.strip()
                == f"{scalar.source_table}.{scalar.target_column}"
            ):
                fields = (scalar.source_column, scalar.target_column)
                forward = scalar.source_column == left[0]
        elif json_source is not None and candidate.get("kind") == "json_family_pair":
            if (
                json_source.source_table == candidate["source_table"]
                and json_source.json_column == candidate.get("json_column")
                and json_source.array_path == candidate.get("array_path", "$")
                and {json_source.source_prefix, json_source.target_prefix}
                == {candidate.get("source_prefix"), candidate.get("target_prefix")}
                and mapping.source_object_id_expression.strip()
                == f"{json_source.source_table}.{json_source.json_column}"
                and mapping.target_object_id_expression.strip()
                == f"{json_source.source_table}.{json_source.json_column}"
            ):
                fields = (json_source.source_prefix, json_source.target_prefix)
                forward = json_source.source_prefix == candidate["source_prefix"]
        if fields is None:
            continue
        sides = ("source", "target") if forward else ("target", "source")
        for side, object_type in zip(
            sides, (mapping.source_object_type, mapping.target_object_type), strict=True
        ):
            obj = objects.get(object_type)
            values = [
                pair.get(side + "_id")
                for pair in candidate.get("observed_pairs", [])
                if isinstance(pair, dict) and pair.get(side + "_id") is not None
            ]
            prefixes = (
                [source.value_prefix for source in obj.reference_sources]
                if obj is not None
                else []
            )
            # A sample miss cannot establish membership failure. A literal ID
            # incompatible with every declared expansion prefix is different:
            # those exact operators cannot produce that observed endpoint.
            incompatible = [
                value
                for value in values
                if isinstance(value, str)
                and prefixes
                and all(isinstance(prefix, str) for prefix in prefixes)
                and not any(value.startswith(prefix) for prefix in prefixes)
            ]
            contradicted = bool(incompatible)
            checks.append(
                {
                    "side": side,
                    "authored_object_type": object_type,
                    "declared_reference_prefixes": sorted(prefixes, key=str),
                    "incompatible_observed_ids": sorted(set(incompatible))[:4],
                    "status": "contradicted_declared_reference_family"
                    if contradicted
                    else "membership_not_established_by_bounded_review",
                }
            )
    return {
        "checks": checks,
        "requires_review": any(
            check["status"] == "contradicted_declared_reference_family"
            for check in checks
        ),
        "complete_endpoint_membership_verified": False,
        "automatic_mapping_changes": False,
    }
