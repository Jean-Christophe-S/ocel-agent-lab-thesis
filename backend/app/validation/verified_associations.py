"""Attach proven raw-tuple source associations without creating another event."""

from app.agents.occurrence_associations import occurrence_association_recipes
from app.domain.models import EventObjectMapping, JoinPath, JoinStep
from app.evidence.registry import completed_probe_outcomes
from app.evidence.signatures import stable_signature
from app.validation.expression_joins import (
    qualified_references,
    untransformed_value_column,
)


def apply_verified_occurrence_associations(state, blueprint, run_directory):
    """Use source/run-owned saved full pairs, not names or checkpoint ID claims.

    A globally unique raw tuple selects an entire canonical row, including any
    unmatched PK dimensions. The secondary clock's unit is irrelevant to this
    raw-value join: the existing canonical event's clock is preserved unchanged.
    This proves a functional source correspondence, not business-label semantics.
    """
    result = blueprint.model_copy(deep=True)
    if state.dataset_provenance is None or state.process_selection is None:
        return result, {"status": "not_assessed", "bindings": []}
    schema = state.schema_context
    pairs = completed_probe_outcomes(
        run_directory,
        schema=schema,
        dataset_id=state.dataset_id,
        dataset_hash=state.dataset_provenance.sha256,
    )
    scope = set(state.process_selection.selected_candidate.relevant_tables)
    pairs = [
        (request, outcome)
        for request, outcome in pairs
        if set(request.tables) <= scope
        and outcome.raw_result is not None
        and not outcome.raw_result.truncated
    ]
    bindings = []
    for recipe in occurrence_association_recipes(
        schema, state.process_selection, result
    ):
        anchor = recipe["canonical_source_table"]
        secondary = recipe["association_source_table"]
        # Existing independent secondary events are never silently merged.
        if any(e.source_table == secondary for e in result.event_mappings):
            continue
        left = [p["association_column"] for p in recipe["column_pairs"]]
        right = [p["canonical_column"] for p in recipe["column_pairs"]]
        correspondence = _full_correspondence(
            schema, pairs, secondary, left, anchor, right
        )
        if correspondence is None:
            continue
        mappings = [e for e in result.event_mappings if e.source_table == anchor]
        if len(mappings) != 1:
            # Multiple interpretations require an explicit identity rule.
            continue
        event = mappings[0]
        pk = set(schema.get_table(anchor).primary_key)
        id_refs = {
            c for t, c in qualified_references(event.event_id_expression) if t == anchor
        }
        clock_refs = set(qualified_references(event.timestamp_expression))
        if (
            not pk
            or not pk <= id_refs
            or event.time_contract is None
            or not clock_refs
            or not clock_refs <= {(anchor, c) for c in right}
            or event.exclude_if_coincident_with is not None
        ):
            continue
        # Do not certify full correspondence if the canonical event drops rows.
        if (
            event.where_condition
            and event.where_condition.strip()
            != event.timestamp_expression + " IS NOT NULL"
        ):
            continue
        proof_ids = list(correspondence["evidence_references"])
        path_name = (
            "verified_associations_"
            + stable_signature(
                {
                    "anchor": anchor,
                    "secondary": secondary,
                    "condition": recipe["candidate_join_condition"],
                }
            ).removeprefix("sha256:")[:12]
        )
        existing_path = next(
            (p for p in result.join_paths if p.name == path_name), None
        )
        path = JoinPath(
            name=path_name,
            base_table=anchor,
            joins=[
                JoinStep(
                    table=secondary,
                    condition=recipe["candidate_join_condition"],
                    join_type="inner",
                )
            ],
        )
        if existing_path and existing_path != path:
            continue
        for edge in recipe["additional_association_edges"]:
            target = edge["target_table"]
            # Only actual declared keys and mapped stable object identities here.
            declared = any(
                fk.source_table == secondary
                and fk.target_table == target
                and fk.source_columns == edge["source_columns"]
                and fk.target_columns == edge["target_columns"]
                for fk in [
                    *schema.foreign_keys,
                    *schema.get_table(secondary).foreign_keys,
                ]
            )
            if not declared or len(edge["source_columns"]) != 1:
                continue
            fk_coverage = _full_source_match(
                schema,
                pairs,
                secondary,
                edge["source_columns"],
                target,
                edge["target_columns"],
            )
            if fk_coverage is None:
                continue
            for obj in result.object_mappings:
                if (
                    obj.source_table != target
                    or obj.reference_sources
                    or untransformed_value_column(obj.object_id_expression)
                    != (target, edge["target_columns"][0])
                    or set(schema.get_table(target).primary_key)
                    != set(edge["target_columns"])
                ):
                    continue
                expression = _qualified(secondary, edge["source_columns"][0])
                existing = next(
                    (
                        m
                        for m in result.event_to_object_mappings
                        if m.event_type == event.event_type
                        and m.object_type == obj.object_type
                        and m.join_path == path_name
                        and m.object_id_expression == expression
                    ),
                    None,
                )
                added = existing is None
                if existing_path is None:
                    result.join_paths.append(path)
                    existing_path = path
                if added:
                    result.event_to_object_mappings.append(
                        EventObjectMapping(
                            event_type=event.event_type,
                            object_type=obj.object_type,
                            object_id_expression=expression,
                            join_path=path_name,
                            qualifier="reference",
                            qualifier_kind="object_role",
                            role_namespace_version="1.0",
                            role_key="reference",
                            qualifier_description=(
                                "Object referenced by a verified raw-tuple "
                                "source association."
                            ),
                        )
                    )
                binding = {
                    "canonical_source_table": anchor,
                    "association_source_table": secondary,
                    "event_type": event.event_type,
                    "object_type": obj.object_type,
                    "join_path": path_name,
                    "object_id_expression": expression,
                    "path_signature": stable_signature(path.model_dump(mode="json")),
                    "source_association_rows": correspondence["source_rows"],
                    "canonical_rows": correspondence["target_rows"],
                    "unmatched_pk_resolved_by": "Complete unique target-row lookup",
                    "unmatched_primary_key_columns": recipe[
                        "unmatched_primary_key_columns"
                    ],
                    "evidence_references": [
                        *proof_ids,
                        *fk_coverage["evidence_references"],
                    ],
                    "mapping_added": added,
                    "new_events": 0,
                    "source_clock_unit_inferred": False,
                    "semantic_occurrence_equivalence_proven": False,
                }
                bindings.append(binding)
    audit = {
        "status": "verified_bindings" if bindings else "no_supported_binding",
        "controller": "verified_occurrence_associations_v1",
        "bindings": bindings,
        "blueprint_before_signature": stable_signature(
            blueprint.model_dump(mode="json")
        ),
        "blueprint_after_signature": stable_signature(result.model_dump(mode="json")),
        "source_queries": 0,
        "new_events": 0,
        "interpretation": (
            "Exact functional source correspondence; "
            "not business-label equivalence."
        ),
    }
    schema.metadata["verified_occurrence_association_bindings"] = bindings
    return result, audit


def validate_verified_association_bindings(schema, blueprint):
    """Never let a later repair silently change a controller-certified tuple."""
    bindings = schema.metadata.get("verified_occurrence_association_bindings", [])
    approved_paths = {binding["join_path"] for binding in bindings}
    if any(
        path.name.startswith("verified_associations_")
        and path.name not in approved_paths
        for path in blueprint.join_paths
    ):
        raise ValueError("Controller-created association lacks renewed source proof.")
    for binding in bindings:
        path = next(
            (p for p in blueprint.join_paths if p.name == binding["join_path"]), None
        )
        mapping = next(
            (
                m
                for m in blueprint.event_to_object_mappings
                if m.event_type == binding["event_type"]
                and m.object_type == binding["object_type"]
                and m.join_path == binding["join_path"]
                and m.object_id_expression == binding["object_id_expression"]
            ),
            None,
        )
        if (
            path is None
            or mapping is None
            or stable_signature(path.model_dump(mode="json"))
            != binding["path_signature"]
        ):
            raise ValueError(
                "Verified occurrence association changed without renewed source proof."
            )


def _exact_pairs(pairs, kind, source, source_columns, target, target_columns):
    expected = set(zip(source_columns, target_columns, strict=True))
    kinds = {kind} if isinstance(kind, str) else set(kind)
    for request, outcome in pairs:
        if request.probe_type.value not in kinds or request.tables != [source, target]:
            continue
        a, b = request.columns.get(source, []), request.columns.get(target, [])
        if len(a) != len(source_columns) or len(a) != len(b):
            continue
        if set(zip(a, b, strict=True)) == expected:
            yield outcome


def _full_source_match(schema, pairs, source, left, target, right):
    total = schema.get_table(source).row_count
    if not isinstance(total, int) or total <= 0:
        return None
    for outcome in _exact_pairs(
        pairs, ("source_overlap", "relation_coverage"), source, left, target, right
    ):
        rows = outcome.raw_result.rows
        if len(rows) != 1:
            continue
        row = rows[0]
        if (
            row.get("source_non_null_rows") == total
            and row.get("matched_source_rows") == total
        ):
            return {
                "source_rows": total,
                "evidence_references": [
                    outcome.raw_result.evidence_id,
                    outcome.summary.summary_id,
                ],
            }
    return None


def _full_correspondence(schema, pairs, source, left, target, right):
    coverage = _full_source_match(schema, pairs, source, left, target, right)
    total = schema.get_table(target).row_count
    if coverage is None or not isinstance(total, int) or total <= 0:
        return None
    for outcome in _exact_pairs(pairs, "join_cardinality", source, left, target, right):
        rows = outcome.raw_result.rows
        # Untruncated groups whose counts cover the complete target population.
        # This resolves missing target-PK dimensions without assuming a default.
        if len(rows) == total and all(row.get("target_rows") == 1 for row in rows):
            return {
                **coverage,
                "target_rows": total,
                "evidence_references": [
                    *coverage["evidence_references"],
                    outcome.raw_result.evidence_id,
                    outcome.summary.summary_id,
                ],
            }
    return None


def _qualified(table, column):
    return ".".join('"' + part.replace('"', '""') + '"' for part in (table, column))
