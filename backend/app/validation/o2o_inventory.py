"""Independent, source-only O2O hypotheses; no planner or reference-log input.

An endpoint pair stored in a source row is stronger evidence than co-occurrence
in an untyped reference list. Neither sampled identity overlap nor field names
establish business meaning. This ledger deliberately keeps those distinctions.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from copy import deepcopy
from itertools import combinations

from app.domain.models import SchemaContext

_SENSITIVE = ("password", "secret", "token", "private_key", "credential", "api_key")
_CLOCK = re.compile(
    r"(?:^|_)(?:time|timestamp|epoch|date|day|clock|seconds|milliseconds|ms|ts)(?:_|$)"
)
_CATEGORY = re.compile(r"(?:^|_)(?:code|status|state|phase|category|flag)(?:_|$)")
_ID_NAME = re.compile(
    r"(?:^|_)(?:id|uuid|key|ref|reference|source|target|from|to)(?:_|$)"
)
_ROLE_NAME = re.compile(r"(?:^|_)(?:role|relation|relationship|predicate|kind)(?:_|$)")
_IDENTITY_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9._:/-]*[-:/_][A-Za-z0-9._:/-]+")
_UUID = re.compile(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
_DATE_VALUE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ].*)?")
_MAX_ROWS = 100
_MAX_COLUMNS = 32
_MAX_JSON_BYTES = 16384


def _sensitive(name):
    return any(word in name.casefold() for word in _SENSITIVE)


def _scalar(value):
    # bools and floating-point measurements are not object identities.
    return type(value) is int or (
        isinstance(value, str)
        and bool(value.strip())
        and len(value) <= 256
        and not _DATE_VALUE.fullmatch(value)
        and not value.lstrip().startswith(("{", "["))
    )


def _identity_token(value):
    return isinstance(value, str) and bool(
        _UUID.fullmatch(value)
        or (_IDENTITY_TOKEN.fullmatch(value) and any(c.isdigit() for c in value))
    )


def _key(value):
    """Retain scalar types: INTEGER 1 is not sampled TEXT '1' identity proof."""
    return type(value).__name__, value


def _stable_id(kind, *recipe):
    digest = hashlib.sha256(
        json.dumps([kind, *recipe], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:20]
    return f"relation:o2o_inventory:{digest}"


def _base(item_id, kind, basis, table, evidence):
    return {
        "item_id": item_id,
        "kind": kind,
        "basis": basis,
        "source_table": table,
        "evidence_references": sorted(set(evidence)),
        "status": "candidate",
        "needs_o2o_decision": True,
        "automatic_mapping_eligible": False,
        "business_meaning": "unverified",
        "direction": "unverified",
        "temporal_persistence": "unverified",
        "requires_verification": [
            "endpoint_identity_and_selected_scope",
            "full_source_pair_support_and_endpoint_membership",
            "source_role_and_direction",
        ],
    }


def _key_references(schema, scope):
    records = {}
    declared = [*schema.foreign_keys]
    for table in schema.tables:
        declared.extend(table.foreign_keys)
    for relation, basis in [
        *((r, "declared_foreign_key") for r in declared),
        *((r, "inferred_value_profile") for r in schema.inferred_relations),
    ]:
        if not {relation.source_table, relation.target_table} <= scope:
            continue
        if any(
            _sensitive(name)
            for name in (
                relation.source_table,
                relation.target_table,
                *relation.source_columns,
                *relation.target_columns,
            )
        ):
            continue
        recipe = (
            relation.source_table,
            tuple(relation.source_columns),
            relation.target_table,
            tuple(relation.target_columns),
        )
        if recipe in records:
            continue
        left = sorted(f"{relation.source_table}.{c}" for c in relation.source_columns)
        right = sorted(f"{relation.target_table}.{c}" for c in relation.target_columns)
        item_id = "relation:" + ",".join(left) + "->" + ",".join(right)
        record = _base(
            item_id,
            "key_reference",
            basis,
            relation.source_table,
            [*("column:" + c for c in left), *("column:" + c for c in right)],
        )
        inferred = basis == "inferred_value_profile"
        verified = not inferred or bool(
            relation.automatic_path_eligible
            and relation.target_unique
            and relation.value_inclusion_ratio == 1
            and relation.source_non_null_rows > 0
            and relation.target_non_null_rows > 0
            and not relation.potential_fan_out_risk
        )
        record.update(
            source_columns=list(relation.source_columns),
            target_table=relation.target_table,
            target_columns=list(relation.target_columns),
            confidence="high" if verified else "low",
            direction="stored_key_to_target_key",
            automatic_mapping_eligible=verified,
            observed_pairs=[],
        )
        if inferred:
            record["evidence_references"].append(relation.evidence_id)
            record["verified_identity_inclusion"] = verified
        records[recipe] = record
    return list(records.values())


def _known_identities(tables):
    targets = []
    json_values = set()
    for table in tables:
        if _sensitive(table.name):
            continue
        rows = (table.sample_rows or [])[:_MAX_ROWS]
        if len(table.primary_key) == 1:
            column = table.primary_key[0]
            if not _sensitive(column):
                values = {_key(r[column]) for r in rows if _scalar(r.get(column))}
                if values:
                    targets.append((table.name, column, values))
        # Already-inspected JSON family samples are literal identity hypotheses,
        # never names or trusted semantic typing for their prefixes.
        for profile in table.metadata.get("json_structure_profiles", []):
            if not isinstance(profile, dict) or _sensitive(
                str(profile.get("column", ""))
            ):
                continue
            for family in profile.get("reference_family_hypotheses", []):
                if isinstance(family, dict):
                    json_values.update(
                        _key(v) for v in family.get("sample_ids", []) if _scalar(v)
                    )
        for row in rows:
            for column, value in row.items():
                if _sensitive(column) or not isinstance(value, str):
                    continue
                if len(value.encode("utf-8")) > _MAX_JSON_BYTES:
                    continue
                try:
                    payload = json.loads(value)
                except ValueError:
                    continue
                _collect_json_identities(payload, json_values)
    return targets, json_values


def _collect_json_identities(node, values, depth=0):
    if depth > 4:
        return
    if isinstance(node, dict):
        for field, value in list(node.items())[:64]:
            if not _sensitive(str(field)):
                _collect_json_identities(value, values, depth + 1)
    elif isinstance(node, list):
        for value in node[:100]:
            _collect_json_identities(value, values, depth + 1)
    elif _scalar(node) and _identity_token(node):
        values.add(_key(node))


def _endpoint_observation(table, column, rows, targets, json_values):
    values = [r.get(column.name) for r in rows if _scalar(r.get(column.name))]
    if not values or _sensitive(column.name) or _CLOCK.search(column.name.casefold()):
        return None
    if column.data_type.upper() in {
        "REAL",
        "FLOAT",
        "DOUBLE",
        "BLOB",
        "JSON",
        "JSONB",
        "DATE",
        "DATETIME",
        "TIMESTAMP",
        "BOOLEAN",
        "BOOL",
    }:
        return None
    if _CATEGORY.search(column.name.casefold()):
        return None
    value_set = {_key(v) for v in values}
    overlaps = [
        {
            "table": name,
            "column": key,
            "matching_sample_value_count": len(value_set & keys),
        }
        for name, key, keys in targets
        if (name, key) != (table.name, column.name) and value_set & keys
    ]
    evidence = []
    if overlaps:
        evidence.append("sampled_target_key_overlap")
    if value_set & json_values:
        evidence.append("sampled_json_identity_overlap")
    if all(_identity_token(v) for v in values):
        evidence.append("literal_identity_token_shape")
    if _ID_NAME.search(column.name.casefold()):
        evidence.append("identifier_field_name")
    if not evidence:
        return None
    # Name alone, a numeric counter or a repeated category is not enough.
    if evidence == ["identifier_field_name"] and not overlaps:
        return None
    return {
        "column": column.name,
        "identity_basis": evidence,
        "non_null_sample_count": len(values),
        "distinct_sample_value_count": len(value_set),
        "sampled_target_keys": overlaps,
        "full_identity_verified": False,
    }


def _scalar_pairs(table, targets, json_values):
    rows = (table.sample_rows or [])[:_MAX_ROWS]
    eligible = []
    for column in sorted(table.columns, key=lambda c: c.name):
        observation = _endpoint_observation(table, column, rows, targets, json_values)
        if observation:
            eligible.append(observation)
    capped = len(eligible) > _MAX_COLUMNS
    eligible = eligible[:_MAX_COLUMNS]
    results = []
    for left, right in combinations(eligible, 2):
        source, target = left["column"], right["column"]
        # A surrogate row ID adds no association evidence between the endpoints.
        # Keep a PK only if it really shares another sampled identity namespace.
        if any(
            observation["column"] in table.primary_key
            and observation["identity_basis"] == ["literal_identity_token_shape"]
            for observation in (left, right)
        ):
            continue
        pairs = [
            {"source_id": row[source], "target_id": row[target]}
            for row in rows
            if _scalar(row.get(source)) and _scalar(row.get(target))
        ]
        if not pairs:
            continue
        record = _base(
            _stable_id("scalar_pair", table.name, source, target),
            "scalar_pair",
            "observed_scalar_pair",
            table.name,
            [f"column:{table.name}.{source}", f"column:{table.name}.{target}"],
        )
        record.update(
            source_columns=[source],
            target_columns=[target],
            target_table=table.name,
            confidence="medium",
            observed_pairs=pairs[:4],
            paired_sample_count=len(pairs),
            distinct_sample_pair_count=len(
                {(_key(p["source_id"]), _key(p["target_id"])) for p in pairs}
            ),
            endpoint_observations=[left, right],
            observed_role_columns=_role_columns(table, rows),
            interpretation=(
                "Two scalar identities are stored in the same row. Map the referenced "
                "endpoint IDs, not the bridge row PK. Pair orientation here is lexical "
                "column order only; verify whether this is a real relationship, an "
                "event-context pair or unrelated attributes."
            ),
        )
        results.append(record)
    return results, capped


def _role_columns(table, rows):
    return [
        {
            "column": column.name,
            "sample_values": list(
                dict.fromkeys(
                    str(row[column.name])
                    for row in rows
                    if _scalar(row.get(column.name))
                )
            )[:4],
            "interpretation": "Literal source label; business predicate unverified.",
        }
        for column in sorted(table.columns, key=lambda c: c.name)
        if _ROLE_NAME.search(column.name.casefold()) and not _sensitive(column.name)
    ][:4]


def _json_pairs(table, json_values):
    grouped = {}
    deferred = set()

    def walk(node, path, column, depth=0):
        if depth > 4:
            deferred.add((column, path, "json_nesting_interpretation_budget_exhausted"))
            return
        if isinstance(node, list):
            if len(node) > 100:
                deferred.add(
                    (column, path, "json_array_interpretation_budget_exhausted")
                )
            if sum(_identity_token(v) for v in node[:100]) > 1:
                deferred.add(
                    (column, path, "untyped_reference_list_is_cooccurrence_only")
                )
            for value in node[:100]:
                if isinstance(value, (dict, list)):
                    walk(value, path + "[]", column, depth + 1)
        elif isinstance(node, dict):
            if len(node) > 64:
                deferred.add(
                    (column, path, "json_field_interpretation_budget_exhausted")
                )
            fields = [
                (field, value)
                for field, value in list(node.items())[:64]
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", field)
                and not _sensitive(field)
            ]
            endpoints = sorted(
                (field, value)
                for field, value in fields
                if _scalar(value)
                and not _ROLE_NAME.search(field.casefold())
                and not _CATEGORY.search(field.casefold())
                and not _CLOCK.search(field.casefold())
                and (_identity_token(value) or _key(value) in json_values)
            )
            if len(endpoints) == 2:
                (left, source), (right, target) = endpoints
                recipe = (column, path + "." + left, path + "." + right)
                entry = grouped.setdefault(recipe, {"pairs": [], "roles": []})
                entry["pairs"].append({"source_id": source, "target_id": target})
                entry["roles"].extend(
                    {"path": path + "." + field, "value": str(value)}
                    for field, value in fields
                    if _ROLE_NAME.search(field.casefold()) and _scalar(value)
                )
            elif len(endpoints) > 2:
                deferred.add(
                    (
                        column,
                        path,
                        "multiple_role_ids_need_explicit_relation_interpretation",
                    )
                )
            for field, value in fields:
                if isinstance(value, (dict, list)):
                    walk(value, path + "." + field, column, depth + 1)

    for row in (table.sample_rows or [])[:_MAX_ROWS]:
        for column in sorted(row):
            value = row[column]
            if _sensitive(column) or not isinstance(value, str):
                continue
            if len(value.encode("utf-8")) > _MAX_JSON_BYTES:
                deferred.add((column, "$", "json_sample_exceeds_interpretation_budget"))
                continue
            try:
                payload = json.loads(value)
            except ValueError:
                continue
            walk(payload, "$", column)
    records = []
    for (column, left, right), observations in sorted(grouped.items()):
        record = _base(
            _stable_id("json_role_pair", table.name, column, left, right),
            "json_role_pair",
            "observed_json_role_pair",
            table.name,
            [f"column:{table.name}.{column}"],
        )
        record.update(
            source_columns=[column],
            target_columns=[column],
            target_table=table.name,
            source_path=left,
            target_path=right,
            confidence="medium",
            observed_pairs=observations["pairs"][:4],
            paired_sample_count=len(observations["pairs"]),
            observed_roles=observations["roles"][:4],
            requires_verification=[
                *record["requires_verification"],
                "same_nested_record_json_binding",
            ],
            interpretation=(
                "Two separately named scalar ID fields occur inside one JSON record. "
                "Keep the same-record binding; paths with [] must not be independently "
                "expanded into a Cartesian product. Lexical field order is not a "
                "verified relationship direction."
            ),
        )
        records.append(record)
    return records, [
        {
            "source_table": table.name,
            "source_column": column,
            "path": path,
            "reason": reason,
        }
        for column, path, reason in sorted(deferred)
    ]


def _json_family_pairs(schema, table):
    """Prospective reviewed pairs, never a co-occurrence-to-business conversion.

    Existing profiles supply the family hypotheses. Actual inspected same-cell
    samples must contain one distinct ID per side. The finite family-pair search
    produces a review ledger only; it never appends O2O mappings.
    """
    records = []
    searched = 0
    family_budget_exhausted = False
    deferred = set()
    for profile in table.metadata.get("json_structure_profiles", []):
        if not isinstance(profile, dict):
            continue
        column = profile.get("column")
        if not isinstance(column, str) or _sensitive(column):
            continue
        paths = {}
        for family in profile.get("reference_family_hypotheses", []):
            if not isinstance(family, dict) or not family.get("sample_ids"):
                continue
            path, prefix = family.get("array_path"), family.get("value_prefix")
            if isinstance(path, str) and isinstance(prefix, str) and prefix:
                paths.setdefault(path, set()).add(prefix)
        for path, prefixes in sorted(paths.items()):
            family_budget_exhausted |= len(prefixes) > 32
            cells = []
            for row in (table.sample_rows or [])[:_MAX_ROWS]:
                value = row.get(column)
                if (
                    not isinstance(value, str)
                    or len(value.encode("utf-8")) > _MAX_JSON_BYTES
                ):
                    continue
                try:
                    node = json.loads(value)
                except ValueError:
                    continue
                for field in path.removeprefix("$").split(".")[1:]:
                    node = node.get(field) if isinstance(node, dict) else None
                if not isinstance(node, list):
                    continue
                # Never test multiplicity on a truncated or filtered array. A
                # later endpoint or unsupported member can invalidate the pair.
                if len(node) > 100:
                    deferred.add(
                        (
                            column,
                            path,
                            "json_family_array_interpretation_budget_exhausted",
                        )
                    )
                    continue
                if any(not isinstance(v, str) or not 0 < len(v) <= 256 for v in node):
                    deferred.add(
                        (column, path, "json_family_array_contains_unsupported_members")
                    )
                    continue
                cells.append(node)
            for left, right in combinations(sorted(prefixes)[:32], 2):
                searched += 1
                if left.startswith(right) or right.startswith(left):
                    continue
                observed = []
                ambiguous = 0
                for cell in cells:
                    left_ids = {value for value in cell if value.startswith(left)}
                    right_ids = {value for value in cell if value.startswith(right)}
                    if len(left_ids) > 1 or len(right_ids) > 1:
                        ambiguous += 1
                    elif len(left_ids) == len(right_ids) == 1:
                        observed.append(
                            {
                                "source_id": next(iter(left_ids)),
                                "target_id": next(iter(right_ids)),
                            }
                        )
                if not observed:
                    continue
                by_left, by_right = {}, {}
                frequencies = Counter(p["source_id"] for p in observed)
                for pair in observed:
                    by_left.setdefault(pair["source_id"], set()).add(pair["target_id"])
                    by_right.setdefault(pair["target_id"], set()).add(pair["source_id"])
                record = _base(
                    _stable_id(
                        "json_family_pair", table.name, column, path, left, right
                    ),
                    "json_family_pair",
                    "observed_typed_json_co_reference",
                    table.name,
                    [f"column:{table.name}.{column}"],
                )
                record.update(
                    source_columns=[column],
                    target_columns=[column],
                    target_table=table.name,
                    json_column=column,
                    array_path=path,
                    source_prefix=left,
                    target_prefix=right,
                    confidence="low",
                    observed_pairs=observed[:4],
                    paired_sample_count=len(observed),
                    ambiguous_sample_rows=ambiguous,
                    sampled_dependency={
                        "max_targets_per_source_id": max(map(len, by_left.values())),
                        "max_sources_per_target_id": max(map(len, by_right.values())),
                        "repeated_source_id_count": sum(
                            n > 1 for n in frequencies.values()
                        ),
                        "complete": False,
                        "business_predicate_established": False,
                    },
                    requires_verification=[
                        *record["requires_verification"],
                        "full_source_no_ambiguous_endpoint_families",
                        "missing_endpoint_rows_skipped_with_audit",
                        "explicit_source_co_reference_interpretation_not_business_ownership",
                    ],
                    interpretation=(
                        "Prospective neutral co-reference recipe for explicit A3 "
                        "review. Sampled dependencies do not establish a "
                        "business predicate or direction. Do not map every candidate "
                        "family pair; a flat list is not an asserted relation graph. "
                        "Rows missing either family are absent optional pairs and "
                        "are skipped with audit counts; multiple distinct IDs in "
                        "either selected family remain blocking."
                    ),
                )
                from app.evidence.registry import REGISTRY_KEY, trusted_probe_ids

                trusted = trusted_probe_ids(
                    schema, source_table=table.name, source_column=column
                )
                focus = {
                    "array_path": path,
                    "left_value_prefix": left,
                    "right_value_prefix": right,
                }
                for acquired in table.metadata.get("json_pair_dependency_profiles", []):
                    if not isinstance(acquired, dict):
                        continue
                    evidence_id = acquired.get("evidence_id")
                    entries = schema.metadata.get(REGISTRY_KEY, {})
                    entry = (
                        entries.get(evidence_id, {})
                        if isinstance(entries, dict)
                        else {}
                    )
                    if not isinstance(entry, dict):
                        continue
                    request = entry.get("request_scope", {})
                    if not isinstance(request, dict):
                        continue
                    if (
                        evidence_id in trusted
                        and acquired.get("column") == column
                        and acquired.get("reference_pair_focus") == focus
                        and request.get("parameters", {}).get("reference_pair_focus")
                        == focus
                        and acquired.get("summary_id") == entry.get("summary_id")
                    ):
                        record["profile"] = deepcopy(acquired)
                        record["evidence_references"].append(evidence_id)
                        # An acquired bounded profile is evidence, not a claim
                        # that the overall source or business graph is complete.
                        break
                records.append(record)
    return (
        records,
        searched,
        family_budget_exhausted,
        [
            {
                "source_table": table.name,
                "source_column": column,
                "path": path,
                "reason": reason,
            }
            for column, path, reason in sorted(deferred)
        ],
    )


def build_o2o_candidate_inventory(
    schema: SchemaContext,
    *,
    scope_tables=None,
    max_candidates: int = 200,
) -> dict:
    """Collect an auditable O2O work list independently of any A3 blueprint.

    No database query, LLM call or schema mutation occurs. Sample observations
    cannot establish exhaustive discovery; every cap and uninspected table stays
    visible. Stored source pairs are candidates, never automatically new facts.
    """
    if type(max_candidates) is not int or max_candidates < 1:
        raise ValueError("max_candidates must be a positive integer")
    scope = set(schema.table_names if scope_tables is None else scope_tables)
    unknown = scope - set(schema.table_names)
    if unknown:
        raise ValueError("Unknown O2O inventory scope: " + ", ".join(sorted(unknown)))
    tables = sorted((t for t in schema.tables if t.name in scope), key=lambda t: t.name)
    targets, json_values = _known_identities(tables)
    items = _key_references(schema, scope)
    deferred = []
    family_pair_searches = 0
    for table in tables:
        if table.row_count == 0:
            continue
        if _sensitive(table.name):
            deferred.append(
                {
                    "source_table": table.name,
                    "reason": "sensitive_source_not_interpreted",
                }
            )
            continue
        scalar, capped = _scalar_pairs(table, targets, json_values)
        json_pairs, json_deferred = _json_pairs(table, json_values)
        family_pairs, searched, family_capped, family_deferred = _json_family_pairs(
            schema, table
        )
        family_pair_searches += searched
        items.extend([*scalar, *json_pairs, *family_pairs])
        deferred.extend(json_deferred)
        deferred.extend(family_deferred)
        if family_capped:
            deferred.append(
                {
                    "source_table": table.name,
                    "reason": "json_family_pair_search_budget_exhausted",
                }
            )
        if capped:
            deferred.append(
                {
                    "source_table": table.name,
                    "reason": "endpoint_column_budget_exhausted",
                }
            )
        if not table.sample_rows:
            deferred.append(
                {"source_table": table.name, "reason": "no_inspected_source_rows"}
            )
        elif len(table.sample_rows) > _MAX_ROWS:
            deferred.append(
                {
                    "source_table": table.name,
                    "reason": "sample_row_interpretation_budget_exhausted",
                }
            )
    items = sorted(items, key=lambda i: (i["kind"] != "key_reference", i["item_id"]))
    return {
        "policy_version": "independent-o2o-inventory:1.0",
        "scope_tables": sorted(scope),
        "items": items[:max_candidates],
        "counts": dict(Counter(i["kind"] for i in items)),
        "candidate_total_count": len(items),
        "returned_candidate_count": min(len(items), max_candidates),
        "truncated_candidate_count": max(0, len(items) - max_candidates),
        "truncated": len(items) > max_candidates,
        "json_family_pair_hypotheses_examined": family_pair_searches,
        "complete": False,
        "deferred_sources": deferred,
        "queries": 0,
        "provider_calls": 0,
        "interpretation": (
            "Independent source observations, not a ground-truth relation count. "
            "Reviewed exclusions and event-context representation remain distinct "
            "from direct O2O. Sampled overlap and co-occurrence do not establish "
            "business predicates; missing candidates do not prove absent relations."
        ),
    }
