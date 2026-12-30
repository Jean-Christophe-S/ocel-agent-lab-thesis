"""Exact row-preserving endpoint completion of an already authored E2O join."""

from app.domain.models import JoinStep, RepairPlan, ReviseBlueprintComponentsOperation
from app.evidence.signatures import stable_signature


def exact_endpoint_extension(schema, blueprint, issue):
    from app.validation.grounded_patches import (
        _same_join_condition,
        expressions_equivalent,
        join_matches_candidate,
    )
    from app.validation.o2o_endpoints import (
        _rewrite_target_expression_through_fk,
        schema_foreign_keys,
    )
    from app.validation.schema_evidence import build_schema_evidence_catalog
    from app.validation.source_reference_o2o import _safe_identity

    if (
        issue.code != "relation_path_candidate_endpoint_mismatch"
        or not issue.blocking
        or len(issue.affected_mapping_ids) != 1
    ):
        return None
    catalog = build_schema_evidence_catalog(schema)
    found = []
    counts = {}
    for index, relation in enumerate(blueprint.event_to_object_mappings):
        key = f"e2o:{relation.event_type}:{relation.object_type}"
        ordinal = counts[key] = counts.get(key, 0) + 1
        component = key if ordinal == 1 else f"{key}:{ordinal}"
        if key != issue.affected_mapping_ids[0]:
            continue
        events = [
            e for e in blueprint.event_mappings if e.event_type == relation.event_type
        ]
        objects = [
            o
            for o in blueprint.object_mappings
            if o.object_type == relation.object_type
        ]
        if len(events) != 1 or len(objects) != 1 or objects[0].reference_sources:
            continue
        event, obj = events[0], objects[0]
        if (
            event.source_table not in schema.table_names
            or obj.source_table not in schema.table_names
        ):
            continue
        primary = schema.get_table(obj.source_table).primary_key
        # Initially scalar PK only: no composite encoding/identity inference.
        if len(primary) != 1 or _safe_identity(obj, schema) is None:
            continue
        prior = next(
            (
                p
                for p in catalog.path_candidates
                if p.evidence_id == relation.path_candidate_id
            ),
            None,
        )
        joins = [j for j in blueprint.join_paths if j.name == relation.join_path]
        if prior is None or len(joins) != 1:
            continue
        authored = joins[0]
        if (
            not prior.steps
            or prior.source_table != event.source_table
            or prior.target_table == obj.source_table
            or obj.source_table in prior.path_tables
            or authored.tables != prior.path_tables
            or not join_matches_candidate(authored, prior)
            or not any(j.join_type == "left" for j in authored.joins)
            or any(j.join_type not in {None, "inner", "left"} for j in authored.joins)
            or issue.observed
            != {"source_table": prior.source_table, "target_table": prior.target_table}
            or issue.expected
            != {"source_table": event.source_table, "target_table": obj.source_table}
        ):
            continue
        for candidate in catalog.paths_between(event.source_table, obj.source_table):
            if (
                candidate.path_tables != prior.path_tables + [obj.source_table]
                or candidate.steps[:-1] != prior.steps
                or any(
                    s.relation_basis != "declared_foreign_key" or s.confidence != "high"
                    for s in candidate.steps
                )
            ):
                continue
            last = candidate.steps[-1]
            if (
                last.direction != "forward"
                or last.expansion_possible
                or last.source_table != prior.target_table
            ):
                continue
            bindings = []
            for fk in schema_foreign_keys(schema):
                if (
                    fk.source_table != last.source_table
                    or fk.target_table != obj.source_table
                    or fk.target_columns != primary
                    or len(fk.source_columns) != 1
                ):
                    continue
                condition = (
                    f"{fk.source_table}.{fk.source_columns[0]} = "
                    f"{fk.target_table}.{fk.target_columns[0]}"
                )
                rewrite = _rewrite_target_expression_through_fk(
                    obj.object_id_expression, obj.source_table, fk
                )
                if (
                    rewrite is not None
                    and _same_join_condition(last.condition, condition)
                    and expressions_equivalent(relation.object_id_expression, rewrite)
                ):
                    bindings.append(fk)
            if len(bindings) != 1:
                continue
            name = (
                "endpoint_"
                + stable_signature(
                    {
                        "mapping": stable_signature(relation),
                        "path": candidate.evidence_id,
                    }
                ).removeprefix("sha256:")[:24]
            )
            extended = authored.model_copy(
                deep=True,
                update={
                    "name": name,
                    "joins": [
                        *[j.model_copy(deep=True) for j in authored.joins],
                        JoinStep(
                            table=obj.source_table,
                            condition=last.condition,
                            join_type="left",
                        ),
                    ],
                },
            )
            collisions = [j for j in blueprint.join_paths if j.name == name]
            if collisions and (len(collisions) != 1 or collisions[0] != extended):
                continue
            found.append(
                {
                    "mapping_index": index,
                    "component_key": component,
                    "relation": relation,
                    "candidate": candidate,
                    "join": extended,
                    "authored_join": authored,
                }
            )
    # Exact broken component and exact prefix+FK must both be unique. Global
    # graph ambiguity is not permission: these authored constraints are proof.
    return found[0] if len(found) == 1 else None


def endpoint_extension_repair_plan(schema, blueprint, issues):
    proofs = [
        (issue, exact_endpoint_extension(schema, blueprint, issue)) for issue in issues
    ]
    proofs = [(issue, proof) for issue, proof in proofs if proof is not None]
    if not proofs:
        return None
    replacements = []
    additions = []
    seen = set()
    evidence = set()
    triggers = []
    names = {j.name for j in blueprint.join_paths}
    for issue, proof in proofs:
        key = proof["component_key"]
        if key in seen:
            return None
        seen.add(key)
        join = proof["join"]
        candidate = proof["candidate"]
        mapping = proof["relation"].model_copy(
            deep=True,
            update={"join_path": join.name, "path_candidate_id": candidate.evidence_id},
        )
        replacements.append(
            {"component_key": key, "value": mapping.model_dump(mode="json")}
        )
        if join.name not in names:
            additions.append({"kind": "join", "value": join.model_dump(mode="json")})
            names.add(join.name)
        evidence.add(candidate.evidence_id)
        triggers.append(issue.issue_id)
    return RepairPlan(
        target_artifact="extraction_blueprint",
        reason=(
            "Complete only an exact authored E2O prefix with one row-preserving "
            "LEFT FK-to-unique-PK terminal edge."
        ),
        triggering_issue_ids=triggers,
        operations=[
            ReviseBlueprintComponentsOperation(
                operation="revise_blueprint_components",
                before_signature=stable_signature(blueprint),
                replacements=replacements,
                additions=additions,
                evidence_ids=sorted(evidence),
                reason=(
                    "Retain all source expressions, qualifiers, identities "
                    "and original shared joins."
                ),
            )
        ],
    )
