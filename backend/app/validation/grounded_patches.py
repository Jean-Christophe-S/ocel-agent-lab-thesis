"""Narrow, evidence-backed corrections. No unit inference or semantic guessing."""

import re
from collections import Counter

from sqlglot import exp, parse_one

from app.domain.models import (
    ExtractionBlueprint,
    SchemaContext,
    TimeContract,
    UpdateEventFieldsOperation,
    ValidationIssue,
)
from app.evidence.signatures import stable_signature
from app.validation.expression_joins import untransformed_value_column
from app.validation.o2o_endpoints import expressions_equivalent

REFERENCE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b")


def timestamp_correction_operations(schema, blueprint, issue):
    """Correct only failed clocks supported by existing source evidence/policy.

    Never drop rows, change event identities, guess units/zones, or replace a
    business clock with a recording clock to make validation pass.
    """
    from app.validation.local_clocks import apply_local_clock_policy

    context = schema.model_copy(deep=True)
    policy = context.metadata.get("local_clock_policy", {}).get("policy", "strict")
    normalized, _audit = apply_local_clock_policy(context, blueprint, policy)
    updated = {m.event_type: m for m in normalized.event_mappings}
    affected = set(issue.affected_mapping_ids)
    operations = []
    for mapping in blueprint.event_mappings:
        if "event_mapping:" + mapping.event_type not in affected:
            continue
        declared = declared_time_correction(schema, mapping)
        if declared is not None:
            operations.append(declared)
            continue
        candidate = updated[mapping.event_type]
        if (candidate.timestamp_expression == mapping.timestamp_expression
            and candidate.time_contract != mapping.time_contract):
            operations.append(UpdateEventFieldsOperation(
                operation="update_event_fields", event_type=mapping.event_type,
                before_signature=stable_signature(mapping.model_dump(mode="json")),
                changes={
                    "time_contract": candidate.time_contract.model_dump(mode="json")
                },
                evidence_ids=["local-calendar:" + mapping.event_type],
                reason=("Authorize the inspected calendar under the explicit "
                        "local-coordinate policy; source timezone stays unknown."),
            ))
    return operations


def declared_time_correction(schema: SchemaContext, mapping):
    contracts = schema.metadata.get("declared_time_contracts", {})
    lookup_clock = _functional_scalar_clock(schema, mapping)
    if lookup_clock is not None:
        key = ".".join(lookup_clock)
        if key not in contracts:
            return None
        contract = TimeContract.model_validate(contracts[key])
        fields = {"encoding", "timezone", "format", "origin"}
        if mapping.time_contract is not None and mapping.time_contract.model_dump(
            include=fields
        ) == contract.model_dump(include=fields):
            return None
        # Preserve the exact lookup/correlation and all row-selection semantics.
        contract.invalid_policy = "reject"
        return UpdateEventFieldsOperation(
            operation="update_event_fields",
            event_type=mapping.event_type,
            before_signature=stable_signature(mapping.model_dump(mode="json")),
            changes={"time_contract": contract.model_dump(mode="json")},
            evidence_ids=["source-time:" + key],
            reason="Apply the declared source clock contract to its functional lookup.",
        )
    references = set(REFERENCE.findall(mapping.timestamp_expression))
    if len(references) != 1:
        return None
    table, column = next(iter(references))
    key = f"{table}.{column}"
    expression = mapping.timestamp_expression.strip()
    # Never rewrite aggregates, subqueries or row-choice semantics as a raw clock.
    if expression != key and not re.fullmatch(
        r"(?is)(?:strftime|datetime)\([^;]*\)", expression
    ):
        return None
    if re.search(r"(?i)\b(select|min|max|coalesce|case|sum)\b", expression):
        return None
    if key not in contracts or table != mapping.source_table:
        return None
    if column not in schema.column_names(table):
        return None
    contract = TimeContract.model_validate(contracts[key])
    fields = {"encoding", "timezone", "format", "origin"}
    if (
        mapping.timestamp_expression == key
        and mapping.time_contract is not None
        and mapping.time_contract.model_dump(include=fields)
        == contract.model_dump(include=fields)
    ):
        return None
    # Never introduce or widen a row exclusion through automatic repair.
    contract.invalid_policy = "reject"
    return UpdateEventFieldsOperation(
        operation="update_event_fields",
        event_type=mapping.event_type,
        before_signature=stable_signature(mapping.model_dump(mode="json")),
        changes={
            "timestamp_expression": key,
            "time_contract": contract.model_dump(mode="json"),
        },
        evidence_ids=["source-time:" + key],
        reason="Use the declared source clock, units and precision.",
    )


def _functional_scalar_clock(schema, mapping):
    """Recognize a direct FK-to-primary-key scalar lookup without row choice.

    Competing FK alternatives do not make a lookup ambiguous when its exact key
    is bound. Fan-out, extra predicates, aggregates and transformations are not
    automatically repaired; their result contract needs separate evidence.
    """
    reference = untransformed_value_column(mapping.timestamp_expression)
    if reference is None or reference[0] not in schema.table_names:
        return None
    try:
        tree = parse_one(mapping.timestamp_expression, read="sqlite")
    except ValueError:
        return None
    while isinstance(tree, (exp.Paren, exp.Subquery)):
        tree = tree.this
    if not isinstance(tree, exp.Select):
        return None
    if len(list(tree.find_all(exp.Select))) != 1 or any(
        tree.args.get(key)
        for key in (
            "joins",
            "group",
            "having",
            "order",
            "limit",
            "offset",
            "distinct",
            "qualify",
            "windows",
            "with_",
        )
    ):
        return None
    source = tree.args.get("from_")
    lookup = source.this if isinstance(source, exp.From) else None
    where = tree.args.get("where")
    if (
        not isinstance(lookup, exp.Table)
        or lookup.name != reference[0]
        or lookup.name == mapping.source_table
        or lookup.alias_or_name == mapping.source_table
        or not isinstance(where, exp.Where)
        or mapping.source_table not in schema.table_names
    ):
        return None
    target = schema.get_table(lookup.name)
    if not target.primary_key or reference[1] not in schema.column_names(target.name):
        return None
    condition = where.this.copy()
    for column in condition.find_all(exp.Column):
        if column.table == lookup.alias_or_name:
            column.set("table", exp.to_identifier(lookup.name))
    foreign_keys = [
        *schema.foreign_keys,
        *schema.get_table(mapping.source_table).foreign_keys,
    ]
    for foreign_key in foreign_keys:
        if (
            foreign_key.source_table != mapping.source_table
            or foreign_key.target_table != target.name
            or set(foreign_key.target_columns) != set(target.primary_key)
            or len(foreign_key.target_columns) != len(target.primary_key)
            or len(foreign_key.source_columns) != len(foreign_key.target_columns)
        ):
            continue

        def column_sql(table, column):
            return exp.column(column, table=table, quoted=True).sql(dialect="sqlite")

        expected = " AND ".join(
            column_sql(mapping.source_table, left)
            + " = "
            + column_sql(target.name, right)
            for left, right in zip(
                foreign_key.source_columns, foreign_key.target_columns, strict=True
            )
        )
        if _same_join_condition(condition.sql(dialect="sqlite"), expected):
            return reference
    return None


def declared_time_issues(schema: SchemaContext, blueprint: ExtractionBlueprint):
    issues = []
    for mapping in blueprint.event_mappings:
        patch = declared_time_correction(schema, mapping)
        if patch is not None:
            issues.append(
                ValidationIssue(
                    issue_id="declared-time-" + mapping.event_type,
                    code="declared_time_contract_mismatch",
                    severity="error",
                    blocking=True,
                    category="blueprint_consistency_validation",
                    message="Event time differs from the declared source contract.",
                    affected_mapping_ids=["event_mapping:" + mapping.event_type],
                    affected_artifact="extraction_blueprint",
                    suggested_repair_target="agent3_blueprint",
                    likely_root_cause="agent3_mapping",
                    supported_repair_strategies=["deterministic_patch"],
                    observed={"expression": mapping.timestamp_expression},
                    expected=patch.changes,
                )
            )
    return issues


def join_matches_candidate(join, candidate) -> bool:
    return (
        join.base_table == candidate.source_table
        and len(join.joins) == len(candidate.steps)
        and all(
            step.table == evidence.target_table
            and _same_join_condition(step.condition, evidence.condition)
            for step, evidence in zip(join.joins, candidate.steps, strict=True)
        )
    )


def _same_join_condition(left: str, right: str) -> bool:
    if expressions_equivalent(left, right):
        return True

    def pairs(value):
        node = parse_one(value, read="sqlite")
        terms = list(node.flatten()) if isinstance(node, exp.And) else [node]
        result = set()
        for term in terms:
            if not isinstance(term, exp.EQ):
                return None
            columns = [term.this, term.expression]
            if not all(isinstance(c, exp.Column) and c.table for c in columns):
                return None
            result.add(
                tuple(sorted((c.table.casefold(), c.name.casefold()) for c in columns))
            )
        return result

    try:
        first, second = pairs(left), pairs(right)
        return first is not None and first == second
    except ValueError:
        return False


def unambiguous_relation_mappings(blueprint):
    """Legacy type-pair operations must not pick the last parallel component."""
    items = [
        *[(f"e2o:{m.event_type}:{m.object_type}", m)
          for m in blueprint.event_to_object_mappings],
        *[(f"o2o:{m.source_object_type}:{m.target_object_type}", m)
          for m in blueprint.object_to_object_mappings],
    ]
    counts = Counter(key for key, _ in items)
    return {key: mapping for key, mapping in items if counts[key] == 1}


def matching_existing_path(schema, blueprint, issue):
    from app.validation.schema_evidence import build_schema_evidence_catalog

    if len(issue.affected_mapping_ids) != 1:
        return None
    mapping_id = issue.affected_mapping_ids[0]
    relations = unambiguous_relation_mappings(blueprint)
    relation = relations.get(mapping_id)
    if relation is None:
        return None
    join = next((j for j in blueprint.join_paths if j.name == relation.join_path), None)
    if join is None:
        return None
    expression = getattr(relation, "object_id_expression", None) or getattr(
        relation, "target_object_id_expression", ""
    )
    required_tables = {table for table, _ in REFERENCE.findall(expression)}
    matches = [
        p
        for p in build_schema_evidence_catalog(schema).path_candidates
        if p.automatic_repair_eligible
        and not p.potential_fan_out_risk
        and not p.ambiguous
        and required_tables <= set(p.path_tables)
        and join_matches_candidate(join, p)
    ]
    return (relation, join, matches[0]) if len(matches) == 1 else None


def e2o_endpoint_repair_candidates(schema, blueprint, issue):
    """Catalog alternatives for an existing E2O path-contract error, not a choice.

    Preserve the current identity and its declared source-field binding. Reverse
    expansion may be intentional for an authored participant relation; only a
    targeted proposal may choose that path and ordinary materialized gates still
    apply. This helper never adds a relation or declares fan-out safe.
    """
    from app.validation.endpoint_extension import exact_endpoint_extension
    exact = exact_endpoint_extension(schema, blueprint, issue)
    if exact is not None:
        return exact["relation"], (exact["candidate"],)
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
    mapping_id = issue.affected_mapping_ids[0]
    relation = unambiguous_relation_mappings(blueprint).get(mapping_id)
    if relation is None or not mapping_id.startswith("e2o:"):
        return None
    events = [
        e for e in blueprint.event_mappings if e.event_type == relation.event_type
    ]
    objects = [
        o for o in blueprint.object_mappings if o.object_type == relation.object_type
    ]
    if len(events) != 1 or len(objects) != 1 or objects[0].reference_sources:
        return None
    source, target = events[0].source_table, objects[0].source_table
    if source not in schema.table_names or target not in schema.table_names:
        return None
    key = schema.get_table(target).primary_key
    if not key or _safe_identity(objects[0], schema) is None or set(
        REFERENCE.findall(objects[0].object_id_expression)
    ) != {
        (target, column) for column in key
    }:
        return None
    catalog = build_schema_evidence_catalog(schema)
    prior = next((p for p in catalog.path_candidates
                  if p.evidence_id == relation.path_candidate_id), None)
    join = next((j for j in blueprint.join_paths if j.name == relation.join_path), None)
    if (
        prior is None or join is None
        or not join_matches_candidate(join, prior)
        or any(step.join_type not in {None, "inner"} for step in join.joins)
        or join.tables != prior.path_tables
        or prior.source_table != source
        or (prior.source_table, prior.target_table) == (source, target)
        or issue.observed != {
            "source_table": prior.source_table, "target_table": prior.target_table,
        }
        or issue.expected != {"source_table": source, "target_table": target}
    ):
        return None
    required = {table for table, _ in REFERENCE.findall(relation.object_id_expression)}
    if not required or not required <= set(schema.table_names):
        return None
    candidates = []
    for candidate in catalog.paths_between(source, target):
        if (
            not required <= set(candidate.path_tables)
            or not candidate.steps
            or any(step.relation_basis != "declared_foreign_key"
                   or step.confidence != "high" for step in candidate.steps)
        ):
            continue
        binding = expressions_equivalent(
            relation.object_id_expression, objects[0].object_id_expression
        )
        last = candidate.steps[-1]
        if not binding and last.direction == "forward":
            for foreign_key in schema_foreign_keys(schema):
                if (
                    foreign_key.source_table != last.source_table
                    or foreign_key.target_table != target
                    or set(foreign_key.target_columns) != set(key)
                    or len(foreign_key.target_columns) != len(key)
                ):
                    continue
                condition = " AND ".join(
                    f"{foreign_key.source_table}.{a} = {target}.{b}"
                    for a, b in zip(foreign_key.source_columns,
                                    foreign_key.target_columns, strict=True)
                )
                rewritten = _rewrite_target_expression_through_fk(
                    objects[0].object_id_expression, target, foreign_key
                )
                if (rewritten is not None
                    and _same_join_condition(last.condition, condition)
                    and expressions_equivalent(
                        relation.object_id_expression, rewritten
                    )):
                    binding = True
        if binding:
            candidates.append(candidate)
    return (relation, tuple(candidates)) if candidates else None
