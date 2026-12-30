"""Preserve direct source key references without guessing business predicates."""

from collections import defaultdict
from hashlib import sha256

from sqlglot import exp, parse_one
from sqlglot.errors import ParseError

from app.domain.models import ForeignKeyInfo, ObjectObjectMapping
from app.domain.relation_semantics import normalize_relation_key
from app.domain.source_identity import source_key_expression
from app.validation.o2o_endpoints import (
    _rewrite_target_expression_through_fk,
    expressions_equivalent,
    identity_key_relations,
    schema_foreign_keys,
)


def _relation_key(relation):
    return (
        relation.source_table,
        tuple(relation.source_columns),
        relation.target_table,
        tuple(relation.target_columns),
    )


def _item_id(relation):
    left = sorted(f"{relation.source_table}.{c}" for c in relation.source_columns)
    right = sorted(f"{relation.target_table}.{c}" for c in relation.target_columns)
    return "relation:" + ",".join(left) + "->" + ",".join(right)


def _safe_identity(obj, schema):
    """Only an existing, complete declared key and its faithful serializer.

    Do not reinterpret expressions, aggregates, lookup subqueries or provisional
    JSON identities as source row identities. The exact controller composite
    recipe is supported only when its FK members cannot be NULL.
    """
    if obj.reference_sources:
        return None
    table = schema.get_table(obj.source_table)
    if not table.primary_key:
        return None
    try:
        tree = parse_one(obj.object_id_expression, read="sqlite")
        recipe = parse_one(
            source_key_expression(table.name, table.primary_key), read="sqlite"
        )
    except ParseError:
        return None

    def faithful(node):
        if isinstance(node, exp.Column):
            return node.table == table.name and node.name in table.primary_key
        if isinstance(node, exp.Literal):
            return node.is_string
        if isinstance(node, exp.Paren):
            return faithful(node.this)
        if isinstance(node, exp.Cast):
            return node.to.sql(dialect="sqlite").upper() == "TEXT" and faithful(
                node.this
            )
        if isinstance(node, exp.DPipe):
            return faithful(node.this) and faithful(node.expression)
        return False

    columns = list(tree.find_all(exp.Column))
    if set((c.table, c.name) for c in columns) != {
        (table.name, name) for name in table.primary_key
    }:
        return None
    if tree == recipe:
        return tree, len(table.primary_key) > 1
    if faithful(tree) and len(columns) == len(table.primary_key):
        return tree, False  # Concatenation/casts propagate a missing key member.
    return None


def _path_for_key(catalog, relation):
    condition = " AND ".join(
        f"{relation.source_table}.{left} = {relation.target_table}.{right}"
        for left, right in zip(
            relation.source_columns, relation.target_columns, strict=True
        )
    )
    return next(
        (
            path
            for path in catalog.path_candidates
            if path.source_table == relation.source_table
            and path.target_table == relation.target_table
            and path.path_length == 1
            and len(path.steps) == 1
            and path.steps[0].direction == "forward"
            and path.steps[0].condition == condition
        ),
        None,
    )


def _represented(blueprint, source, target, target_expression):
    for mapping in blueprint.object_to_object_mappings:
        if (
            mapping.source_object_type == source.object_type
            and mapping.target_object_type == target.object_type
            and mapping.join_path is None
            and expressions_equivalent(
                mapping.source_object_id_expression, source.object_id_expression
            )
            and expressions_equivalent(
                mapping.target_object_id_expression, target_expression
            )
        ):
            return mapping
    return None


def apply_source_reference_o2o(schema, blueprint, selection, catalog):
    """Add literal field references; all ordinary endpoint gates still apply.

    Declared keys may contain bad source data; these mappings deliberately retain
    non-null orphans for full validation rather than filtering them away. A fully
    checked inferred key establishes value identity only, not business meaning.
    No query or provider call is performed here.
    """
    from app.validation.source_reference_metadata import (
        complete_authored_scalar_reference_metadata,
    )

    blueprint, metadata_completion = complete_authored_scalar_reference_metadata(
        schema, blueprint, selection
    )
    scope = set(selection.selected_candidate.relevant_tables)
    declared = {_relation_key(key) for key in schema_foreign_keys(schema)}
    # Exclude arbitrary metadata aliases. Only the declared/inferred schema
    # contracts are automatic inputs here, not a caller-supplied proof list.
    eligible = {
        _relation_key(key): key
        for key in identity_key_relations(schema)
        if _relation_key(key) in declared
        or key.metadata.get("relation_basis") == "inferred_value_profile"
    }
    relations = {_relation_key(key): key for key in schema_foreign_keys(schema)}
    for relation in schema.inferred_relations:
        key = ForeignKeyInfo(
            source_table=relation.source_table,
            source_columns=relation.source_columns,
            target_table=relation.target_table,
            target_columns=relation.target_columns,
            metadata={
                "relation_basis": "inferred_value_profile",
                "relation_evidence_id": relation.evidence_id,
            },
        )
        relations.setdefault(_relation_key(key), key)
        if relation.source_non_null_rows <= 0 or relation.target_non_null_rows <= 0:
            eligible.pop(_relation_key(key), None)
    objects = defaultdict(list)
    for obj in blueprint.object_mappings:
        objects[obj.source_table].append(obj)
    decisions = {item.item_id: item for item in blueprint.coverage_decisions}
    old = schema.metadata.get("source_reference_o2o_audit", {})
    added_keys = set(old.get("added_mapping_keys", []))
    additions, records = [], []
    annotation_updates = {}
    for key, relation in sorted(relations.items()):
        record = {
            "item_id": _item_id(relation),
            "source_table": relation.source_table,
            "source_columns": relation.source_columns,
            "target_table": relation.target_table,
            "target_columns": relation.target_columns,
            "basis": "declared_foreign_key"
            if key in declared
            else "inferred_value_profile",
            "evidence_references": [
                *(
                    f"column:{relation.source_table}.{c}"
                    for c in relation.source_columns
                ),
                *(
                    f"column:{relation.target_table}.{c}"
                    for c in relation.target_columns
                ),
                *(
                    [relation.metadata["relation_evidence_id"]]
                    if relation.metadata.get("relation_evidence_id")
                    else []
                ),
            ],
            "status": "deferred",
        }
        records.append(record)
        decision = decisions.get(record["item_id"])
        if not {relation.source_table, relation.target_table} <= scope:
            record["reason"] = "outside_selected_scope"
            continue
        if decision is not None and decision.basis == "outside_scope":
            record["reason"] = "explicit_outside_scope_decision"
            continue
        if key not in eligible:
            record["reason"] = "inferred_key_not_fully_verified"
            continue
        if not set(relation.source_columns) <= set(
            schema.column_names(relation.source_table)
        ) or not set(relation.target_columns) <= set(
            schema.column_names(relation.target_table)
        ):
            record["reason"] = "key_columns_not_in_inspected_schema"
            continue
        source_objects = objects[relation.source_table]
        target_objects = objects[relation.target_table]
        if len(source_objects) != 1 or len(target_objects) != 1:
            record["reason"] = "missing_or_ambiguous_mapped_object_endpoints"
            continue
        source, target = source_objects[0], target_objects[0]
        source_id = _safe_identity(source, schema)
        target_id = _safe_identity(target, schema)
        if source_id is None or target_id is None:
            record["reason"] = "unsupported_or_unverified_object_identity"
            continue
        if set(relation.target_columns) != set(
            schema.get_table(target.source_table).primary_key
        ):
            record["reason"] = "target_key_is_not_the_mapped_complete_identity"
            continue
        if target_id[1] and any(
            schema.get_table(source.source_table)
            .columns[schema.column_names(source.source_table).index(column)]
            .nullable
            is not False
            for column in relation.source_columns
        ):
            record["reason"] = "nullable_composite_serializer_requires_null_binding"
            continue
        rewritten = _rewrite_target_expression_through_fk(
            target.object_id_expression, target.source_table, relation
        )
        if rewritten is None:
            record["reason"] = "unsupported_exact_key_rewrite"
            continue
        path = _path_for_key(catalog, relation)
        if source.source_table != target.source_table and path is None:
            record["reason"] = "no_exact_catalog_key_path"
            continue
        if path is not None:
            record["evidence_references"].append(path.evidence_id)
        existing = _represented(blueprint, source, target, rewritten)
        if existing is not None:
            # A full provider revision may omit optional annotations. Restore
            # only an exact predicate recorded as controller-owned, never infer
            # its provenance from a name or replace an authored business claim.
            if (
                (existing.relation_type or existing.qualifier) in added_keys
                and existing.semantic_basis != "source_reference"
                and existing.semantic_interpretation is None
            ):
                annotation_updates[id(existing)] = existing.model_copy(
                    update={"semantic_basis": "source_reference"}
                )
            record.update(
                status="represented",
                qualifier=existing.relation_type or existing.qualifier,
                reason="existing_authored_mapping_preserved",
            )
            continue
        # Keep exact source roles distinct, including opaque names and two FK
        # fields pointing to the same target. The hash prevents lossy spelling
        # normalization (a-b vs a_b, composite separators or casing) collisions.
        field = normalize_relation_key("_".join(relation.source_columns)) or "field"
        digest = sha256(repr(key).encode()).hexdigest()[:12]
        predicate = f"reference_via_{field}_{digest}"
        mapping = ObjectObjectMapping(
            source_object_type=source.object_type,
            target_object_type=target.object_type,
            source_object_id_expression=source.object_id_expression,
            target_object_id_expression=rewritten,
            qualifier=predicate,
            semantic_basis="source_reference",
            predicate_namespace_version="domain:1.0",
            relation_type=predicate,
            inverse_relation_type=f"referenced_from_{field}_{digest}",
            canonical_direction="forward",
            relation_description=(
                f"Source key reference {_item_id(relation)}; basis={record['basis']}; "
                f"evidence={', '.join(record['evidence_references'])}. "
                "direction follows source key to target identity. Only the literal "
                "source-field role is established; business predicate and temporal "
                "persistence are unknown. No event clock or new event is inferred."
            ),
            path_candidate_id=path.evidence_id if path is not None else None,
        )
        additions.append(mapping)
        added_keys.add(predicate)
        record.update(
            status="added", qualifier=predicate, reason="literal_source_reference"
        )
    mappings = [
        *(
            annotation_updates.get(id(m), m)
            for m in blueprint.object_to_object_mappings
        ),
        *additions,
    ]
    active = {m.relation_type or m.qualifier for m in mappings}
    active_completion_keys = {
        (m.source_object_type, m.target_object_type, m.relation_type)
        for m in mappings
    }
    prior_completion = old.get("authored_metadata_completion", {})
    history = {
        (
            record["source_object_type"],
            record["target_object_type"],
            record["mapping_key"],
        ): record
        for record in [
            *prior_completion.get("completed_mapping_records", []),
            *metadata_completion["decisions"],
        ]
        if record.get("status") == "completed"
        and (
            record.get("source_object_type"),
            record.get("target_object_type"),
            record.get("mapping_key"),
        ) in active_completion_keys
    }
    metadata_completion["completed_mapping_count"] = len(history)
    metadata_completion["completed_mapping_records"] = list(history.values())
    audit = {
        "policy_version": "source-key-reference:1.0",
        "considered_key_count": len(records),
        "added_mapping_count": len(added_keys & active),
        "added_this_pass_count": len(additions),
        "annotation_restore_count": len(annotation_updates),
        "represented_key_count": sum(
            r["status"] in {"added", "represented"} for r in records
        ),
        "deferred_key_count": sum(r["status"] == "deferred" for r in records),
        "added_mapping_keys": sorted(added_keys & active),
        "decisions": records,
        "semantic_correctness": "source_reference_only_business_meaning_unverified",
        "queries": 0,
        "provider_calls": 0,
        "authored_metadata_completion": metadata_completion,
    }
    schema.metadata["source_reference_o2o_audit"] = audit
    result = blueprint.model_copy(update={"object_to_object_mappings": mappings})
    return result, audit
