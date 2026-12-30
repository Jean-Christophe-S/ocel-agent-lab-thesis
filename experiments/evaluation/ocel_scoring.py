"""Provider-free OCEL 2.0 comparison using an explicit offline dataset profile.

Read the stored SQLite facts, never an importer's filtered representation. Labels
are aligned globally from source-grounded instance membership with the existing
auditable one-to-one matcher. This measures recovered concepts/partitions, not the
readability or linguistic correctness of the names. Roles are never inferred from
endpoint overlap. All benchmark-specific decisions live in the offline profile.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC
from decimal import Decimal
from functools import lru_cache
from itertools import islice
from pathlib import Path
from typing import Any

import yaml
from app.validation.timestamps import parse_timestamp

from experiments.evaluation.relation_review import (
    canonical_relation,
    canonical_role,
    checked_registry,
    review_pool,
)
from experiments.evaluation.semantic_alignment import (
    InstanceEvidence,
    SemanticConceptRule,
    SemanticEquivalenceRegistry,
    align_types,
)

PROTOCOL = "thesis-ocel-scoring-v2"
PROFILE_PATH = Path(__file__).resolve().parents[1] / "protocols/thesis_scoring_v2.yaml"
TECHNICAL = {
    "ocel_id",
    "ocel_time",
    "ocel_changed_field",
    "ocel:activity",
    "source_table",
    "source_pk",
    "source_record_id",
    "event_type",
    "ocel_clock_scope",
    "ocel_raw_local_clock",
    "ocel_raw_activity",
    "ocel_time_basis",
}


class ScoringInputError(ValueError):
    """An artifact cannot be compared safely; never silently repair it."""


def label(value: Any) -> str:
    return _label_text(str(value))


@lru_cache(maxsize=4096)
def _label_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    text = re.sub(r"([A-Z])([A-Z][a-z])", r"\1 \2", text)
    return " ".join(re.sub(r"[\s_-]+", " ", text).casefold().split())


def timestamp(value: Any) -> str:
    return parse_timestamp(str(value).replace(" ", "T", 1)).astimezone(UTC).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _present(value: Any) -> bool:
    return value is not None and value != ""


def _value(value: Any) -> tuple[str, str]:
    if isinstance(value, (int, float)):
        number = Decimal(str(value))
        return "number", str(number.normalize())
    if isinstance(value, bytes):
        return "bytes", value.hex()
    return "text", str(value)


@dataclass
class Record:
    id: str
    type: str
    identity: tuple
    time: str | None = None
    attributes: set[tuple] = field(default_factory=set)


@dataclass
class Log:
    objects: dict[str, Record]
    events: dict[str, Record]
    e2o: list[tuple[str, str, str]]
    o2o: list[tuple[str, str, str]]
    audit: Counter


def _object_identity(row: dict, namespace: str, partition: str) -> tuple:
    # Only an entire source key in the declared globally unique namespace is
    # accepted. Never strip arbitrary wrappers or match numeric ID suffixes.
    for key in (row.get("source_pk"), row["ocel_id"]):
        if _present(key) and str(key).startswith(namespace):
            return "global_object", str(key)
    if _present(row.get("source_table")) and _present(row.get("source_pk")):
        return "source_object", str(row["source_table"]), str(row["source_pk"])
    return "unresolved_object", partition, str(row["ocel_id"])


def read_ocel(path: Path, *, namespace: str, partition: str) -> Log:
    """Read all rows, including objects with no E2O links and attribute history."""
    objects, events, audit = {}, {}, Counter()
    if not path.is_file():
        raise ScoringInputError(f"Missing OCEL: {path}")
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        connection.row_factory = sqlite3.Row
        for kind, records in (("object", objects), ("event", events)):
            for mapping in connection.execute(
                f"SELECT ocel_type, ocel_type_map FROM {kind}_map_type ORDER BY ocel_type"
            ):
                type_name, mapped = mapping
                for raw in connection.execute(
                    "SELECT * FROM " + _quote(kind + "_" + mapped)
                ):
                    row = dict(raw)
                    rid = str(row["ocel_id"])
                    time = None
                    if kind == "object":
                        identity = _object_identity(row, namespace, partition)
                    else:
                        try:
                            time = timestamp(row["ocel_time"])
                        except ValueError as exc:
                            raise ScoringInputError(
                                f"Invalid/naive event time: {rid}"
                            ) from exc
                        source_key = row.get("source_record_id")
                        if not _present(source_key):
                            source_key = row.get("source_pk")
                        identity = (
                            (
                                "source_event",
                                str(row["source_table"]),
                                str(source_key),
                                time,
                            )
                            if _present(row.get("source_table"))
                            and _present(source_key)
                            else ("unresolved_event", partition, rid, time)
                        )
                        if row.get("ocel_time_basis") == "local_coordinate":
                            audit["local_coordinate_events_not_verified_utc"] += 1
                    if rid in records:
                        if kind == "event" or records[rid].type != type_name:
                            raise ScoringInputError(f"Repeated {kind} ID/type: {rid}")
                        if records[rid].identity[0] == "unresolved_object":
                            records[rid].identity = identity
                        elif identity[0] == "unresolved_object":
                            pass  # Sparse history rows do not erase provenance.
                        elif records[rid].identity != identity:
                            raise ScoringInputError(
                                f"Inconsistent object provenance: {rid}"
                            )
                        audit["additional_object_attribute_rows"] += 1
                    else:
                        records[rid] = Record(rid, type_name, identity, time)
                    changed = (
                        row.get("ocel_changed_field") if kind == "object" else None
                    )
                    for name, value in row.items():
                        if name in TECHNICAL or value is None:
                            continue
                        if changed and name != changed:
                            continue
                        change_time = None
                        if changed:
                            try:
                                change_time = timestamp(row.get("ocel_time"))
                            except ValueError as exc:
                                raise ScoringInputError(
                                    f"Invalid attribute-change time: {rid}"
                                ) from exc
                        # A timestamp without changed_field is not a state-change
                        # observation. In particular, 1970 sentinels stay static.
                        records[rid].attributes.add(
                            (label(name), _value(value), change_time)
                        )
            if not records:
                raise ScoringInputError(f"OCEL has no {kind}s")
            core = {
                (str(row[0]), str(row[1]))
                for row in connection.execute(f"SELECT ocel_id, ocel_type FROM {kind}")
            }
            if core != {(record.id, record.type) for record in records.values()}:
                raise ScoringInputError(f"{kind} core/type-table mismatch")
        relations = {}
        for name, table, left, right, left_records, right_records in (
            ("e2o", "event_object", "ocel_event_id", "ocel_object_id", events, objects),
            (
                "o2o",
                "object_object",
                "ocel_source_id",
                "ocel_target_id",
                objects,
                objects,
            ),
        ):
            rows = []
            for a, b, role in connection.execute(
                f"SELECT {left}, {right}, ocel_qualifier FROM {table}"
            ):
                a, b = str(a), str(b)
                if a not in left_records or b not in right_records:
                    raise ScoringInputError(f"Dangling {name} endpoint")
                rows.append((a, b, "" if role is None else str(role)))
            relations[name] = rows
            audit[f"{name}_exact_duplicate_rows"] = len(rows) - len(set(rows))
        audit["sqlite_integrity_ok"] = (
            connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        )
        if (
            not audit["sqlite_integrity_ok"]
            or connection.execute("PRAGMA foreign_key_check").fetchone()
        ):
            raise ScoringInputError("SQLite integrity/foreign-key check failed")
    for kind, records in (("objects", objects), ("events", events)):
        audit[f"{kind}_unresolved_identity"] = sum(
            r.identity[0].startswith("unresolved") for r in records.values()
        )
        audit[f"{kind}_duplicate_identity_excess"] = len(records) - len(
            {r.identity for r in records.values()}
        )
    return Log(objects, events, relations["e2o"], relations["o2o"], audit)


def _registry(reference: Log, rules: dict) -> SemanticEquivalenceRegistry:
    categories = {}
    for category, records in (
        ("object_types", reference.objects),
        ("event_types", reference.events),
    ):
        canonical = sorted({label(r.type) for r in records.values()})
        categories[category] = [
            SemanticConceptRule(
                rule_id=f"{category}:{name}",
                concept_id=name,
                canonical_label=name,
                accepted_labels=rules.get("type_aliases", {})
                .get(category, {})
                .get(name, []),
                basis="reviewed_reference",
                provenance=["frozen reference type vocabulary"],
            )
            for name in canonical
        ]
    return SemanticEquivalenceRegistry(
        registry_id=PROTOCOL,
        registry_version="2",
        protocol_version="2",
        frozen_before_formal_evaluation=True,
        development_status="offline scoring only",
        **categories,
    )


def _type_alignment(predicted: dict, expected: dict, registry, category):
    def evidence(records):
        # Duplicate facts remain in the final Counter. Type correspondence uses
        # unique identity/type memberships, so extra copies cannot boost a type.
        unique = {(r.identity, label(r.type)) for r in records.values()}
        return [
            InstanceEvidence(instance_id=json.dumps([key, name]), type_label=name)
            for key, name in sorted(unique)
        ]

    p, r = evidence(predicted), evidence(expected)
    by_identity = []
    for items in (p, r):
        groups = defaultdict(list)
        for item in items:
            groups[json.dumps(json.loads(item.instance_id)[0])].append(item.instance_id)
        by_identity.append(groups)
    mapping = {
        ids[0]: by_identity[1][key][0]
        for key, ids in by_identity[0].items()
        if len(ids) == 1 and len(by_identity[1].get(key, [])) == 1
    }
    return align_types(
        p,
        r,
        mapping,
        registry,
        category,
        instance_evidence_levels=dict.fromkeys(mapping, "source_provenance"),
    )


def counter_score(predicted: Counter, reference: Counter) -> dict:
    tp = sum(min(n, reference.get(key, 0)) for key, n in predicted.items())
    np, nr = sum(predicted.values()), sum(reference.values())
    return {
        "tp": tp,
        "fp": np - tp,
        "fn": nr - tp,
        "predicted": np,
        "reference": nr,
        "precision": tp / np if np else (0.0 if nr else None),
        "recall": tp / nr if nr else None,
        "f1": 2 * tp / (np + nr) if np + nr else None,
        "applicable": bool(np + nr),
        "additional_unmatched_examples": list(
            islice(
                (
                    repr(key)
                    for key, n in predicted.items()
                    if n > reference.get(key, 0)
                ),
                10,
            )
        ),
        "missing_examples": list(
            islice(
                (
                    repr(key)
                    for key, n in reference.items()
                    if n > predicted.get(key, 0)
                ),
                10,
            )
        ),
    }


def _facts(log: Log, type_maps: dict, rules: dict, *, reference: bool):
    def typed(record, category):
        name = label(record.type)
        mapped = (
            name if reference else type_maps[category].get(name, "unmapped:" + name)
        )
        return record.identity, mapped

    objects = {rid: typed(r, "objects") for rid, r in log.objects.items()}
    events = {rid: typed(r, "events") for rid, r in log.events.items()}
    facts = {
        "objects": Counter(objects.values()),
        "events": Counter(events.values()),
        "qualified_e2o": Counter(),
        "qualified_o2o": Counter(),
        "unqualified_e2o": Counter(),
        "unqualified_o2o": Counter(),
        "o2o_endpoint_pairs": Counter(),
        "event_attributes": Counter(),
        "object_attributes": Counter(),
    }
    for a, b, role in log.e2o:
        normalized = label(role)
        normalized = rules.get("e2o_role_aliases", {}).get(normalized, normalized)
        facts["qualified_e2o"][(events[a], objects[b], normalized)] += 1
    # Ignore multiple qualifiers on the same RAW endpoints for the supplementary
    # measure, but preserve extra relations caused by duplicate event/object IDs.
    facts["unqualified_e2o"].update(
        (events[a], objects[b]) for a, b in {(a, b) for a, b, _ in log.e2o}
    )
    inverse = rules.get("o2o_inverse_labels", {})
    for a, b, role in log.o2o:
        normalized = label(role)
        if normalized in inverse:
            a, b, normalized = b, a, inverse[normalized]
        normalized = rules.get("o2o_role_aliases", {}).get(normalized, normalized)
        facts["qualified_o2o"][(objects[a], objects[b], normalized)] += 1
    # Ignore role text and retain the stored direction for this diagnostic.
    pairs = {(a, b) for a, b, _ in log.o2o}
    facts["unqualified_o2o"].update((objects[a], objects[b]) for a, b in pairs)
    # This measures pair recovery only, NOT direction or business semantics.
    # Collapse roles and reverse serializations on the same RAW object pair;
    # separate duplicate export identities still count as extra predictions.
    facts["o2o_endpoint_pairs"].update(
        tuple(sorted((objects[a], objects[b])))
        for a, b in {tuple(sorted((a, b))) for a, b, _ in log.o2o}
    )
    for category, records, owners in (
        ("object_attributes", log.objects, objects),
        ("event_attributes", log.events, events),
    ):
        for rid, record in records.items():
            for attribute in record.attributes:
                facts[category][(owners[rid], *attribute)] += 1
    return facts


def ocdfg_edges(log: Log, object_type_map=None, event_type_map=None):
    """Unweighted edges only between adjacent singleton timestamp groups.

    This is explicitly a group-adjacency variant, not an ID-sorted total-order
    PM4Py OC-DFG. Ambiguous groups remain in place, so excluding their edges
    cannot create new adjacency. Support is collapsed across object instances.
    """
    linked = defaultdict(set)
    for event, obj, _ in log.e2o:
        linked[obj].add(event)
    edges, frequencies, audit = set(), Counter(), Counter()
    for obj, event_ids in linked.items():
        object_type = label(log.objects[obj].type)
        if object_type_map is not None:
            object_type = object_type_map.get(object_type, "unmapped:" + object_type)
        groups = defaultdict(set)
        for eid in event_ids:
            event = log.events[eid]
            activity = label(event.type)
            if event_type_map is not None:
                activity = event_type_map.get(activity, "unmapped:" + activity)
            groups[event.time].add(activity)
        raw_time_counts = Counter(log.events[eid].time for eid in event_ids)
        audit["object_timestamp_tie_groups"] += sum(
            n > 1 for n in raw_time_counts.values()
        )
        ordered = sorted(groups)
        for before, after in zip(ordered, ordered[1:]):
            audit["adjacent_timestamp_group_pairs"] += 1
            if raw_time_counts[before] != 1 or raw_time_counts[after] != 1:
                audit["excluded_ambiguous_adjacent_group_pairs"] += 1
                continue
            for left in groups[before]:
                for right in groups[after]:
                    edge = (object_type, left, right)
                    edges.add(edge)
                    frequencies[edge] += 1
    audit["objects_without_events"] = len(log.objects) - len(linked)
    audit["events_without_objects"] = len(log.events) - len({e for e, _, _ in log.e2o})
    return Counter(dict.fromkeys(edges, 1)), frequencies, dict(audit)


def _reviewed_facts(facts, registry, scope):
    """Apply reviewed label rules only to relationships; reuse large fact tables."""

    @lru_cache(maxsize=None)
    def role(value):
        return label(canonical_role(value, registry, scope))

    @lru_cache(maxsize=None)
    def predicate(left_type, right_type, value):
        a, b, value = canonical_relation(
            ("left", left_type), ("right", right_type), value, registry, scope
        )
        return a[0] == "right", label(value)

    result = {**facts, "qualified_e2o": Counter(), "qualified_o2o": Counter()}
    for (a, b, value), n in facts["qualified_e2o"].items():
        result["qualified_e2o"][a, b, role(value)] += n
    for (a, b, value), n in facts["qualified_o2o"].items():
        swap, value = predicate(a[1], b[1], value)
        result["qualified_o2o"][(b, a, value) if swap else (a, b, value)] += n
    return result


def score_exports(prediction: Path, reference: Path, rules: dict) -> dict:
    """Score raw facts. Callers report independent conformance separately."""
    p = read_ocel(
        prediction, namespace=rules["global_object_namespace"], partition="prediction"
    )
    r = (
        p
        if prediction.resolve() == reference.resolve()
        else read_ocel(
            reference, namespace=rules["global_object_namespace"], partition="reference"
        )
    )
    registry = _registry(r, rules)
    alignment = {
        "objects": _type_alignment(p.objects, r.objects, registry, "object_types"),
        "events": _type_alignment(p.events, r.events, registry, "event_types"),
    }
    maps = {key: result.mapping for key, result in alignment.items()}
    pf = _facts(p, maps, rules, reference=False)
    rf = pf if r is p else _facts(r, maps, rules, reference=True)
    scores = {name: counter_score(pf[name], rf[name]) for name in rf}
    equivalences = checked_registry(rules.get("relation_equivalence_registry"))
    if equivalences is not None:
        scope = rules.get("dataset", "*")
        ep = _reviewed_facts(pf, equivalences, scope)
        er = ep if r is p else _reviewed_facts(rf, equivalences, scope)
    else:
        ep, er = pf, rf
    qualified = {
        name: counter_score(ep[name], er[name])
        for name in ("qualified_e2o", "qualified_o2o")
    }
    pe, _, pa = ocdfg_edges(p, maps["objects"], maps["events"])
    re_, _, ra = ocdfg_edges(r)
    types = sorted({edge[0] for edge in pe.keys() | re_.keys()})
    per_type = {
        name: counter_score(
            Counter({k: v for k, v in pe.items() if k[0] == name}),
            Counter({k: v for k, v in re_.items() if k[0] == name}),
        )
        for name in types
    }
    f1s = [score["f1"] for score in per_type.values() if score["f1"] is not None]

    # Structural diagnostics give no credit for type/activity/role meaning.
    def structural(log):
        return {
            "objects": Counter(r.identity for r in log.objects.values()),
            "events": Counter(r.identity for r in log.events.values()),
            "e2o": Counter(
                (log.events[a].identity, log.objects[b].identity)
                for a, b in {(a, b) for a, b, _ in log.e2o}
            ),
            "o2o": Counter(
                (log.objects[a].identity, log.objects[b].identity)
                for a, b in {(a, b) for a, b, _ in log.o2o}
            ),
        }

    def profile(log):
        linked = defaultdict(set)
        objects = set()
        for event, obj, _ in log.e2o:
            linked[event].add(obj)
            objects.add(obj)
        return {
            "event_count": len(log.events),
            "object_count": len(log.objects),
            "events_without_objects_fraction": (len(log.events) - len(linked))
            / len(log.events),
            "objects_without_events_fraction": (len(log.objects) - len(objects))
            / len(log.objects),
            "events_with_multiple_objects_fraction": sum(
                len(x) > 1 for x in linked.values()
            )
            / len(log.events),
            "activity_counts": dict(
                sorted(Counter(r.type for r in log.events.values()).items())
            ),
            "object_type_counts": dict(
                sorted(Counter(r.type for r in log.objects.values()).items())
            ),
        }

    ps, rs = structural(p), structural(r)
    return {
        "protocol": PROTOCOL,
        "inputs": {
            "prediction_sha256": sha256(prediction),
            "reference_sha256": sha256(reference),
        },
        "primary": {
            name: scores[name]
            for name in ("objects", "events", "unqualified_e2o", "o2o_endpoint_pairs")
        },
        "qualified": qualified,
        "strict_qualified": {name: scores[name] for name in qualified},
        "equivalence_registry": {
            "digest": equivalences.digest() if equivalences else None,
            "frozen_before_formal_evaluation": equivalences.frozen_before_formal_evaluation
            if equivalences
            else None,
            "interpretation": "Same source-reviewed aliases/inverses for every method; no endpoint-derived role credit.",
        },
        "relation_review_pool": review_pool(ep, er, rules.get("dataset", "*")),
        "supplementary": {
            name: scores[name]
            for name in (
                "unqualified_e2o",
                "unqualified_o2o",
                "event_attributes",
                "object_attributes",
            )
        },
        "structural_identity_only": {
            name: counter_score(ps[name], rs[name]) for name in rs
        },
        "ocdfg": {
            "definition": "unweighted edges between adjacent singleton timestamp groups; no bridging ties",
            "edges": counter_score(pe, re_),
            "by_object_type": per_type,
            "macro_f1_across_object_types": sum(f1s) / len(f1s) if f1s else None,
        },
        "alignment": {
            name: result.model_dump(mode="json") for name, result in alignment.items()
        },
        "linkage_profile": {"prediction": profile(p), "reference": profile(r)},
        "audit": {
            "prediction": {**dict(p.audit), **pa},
            "reference": {**dict(r.audit), **ra},
        },
        "interpretation": "Source-grounded concept/partition agreement under a fixed bijection, not name readability. Primary E2O ignores roles; primary O2O counts unordered endpoint pairs, NOT directed business correctness. Qualified role/direction agreement is separate, with strict scores retained. Unknown qualifiers are not inferred from endpoint overlap. Stored-time agreement does not verify the source timezone. Extra facts remain unmatched pending separate source review.",
    }


def assess_export(prediction: Path, reference: Path, rules: dict) -> dict:
    """Import success is required; lossless importer retention is separate."""
    from experiments.evaluation.quality_metrics import inspect_export

    try:
        conformance = inspect_export(prediction)
    except Exception as exc:
        return {
            "export_success": False,
            "primary": None,
            "conformance": {"error": str(exc), "error_type": type(exc).__name__},
        }
    success = bool(
        conformance["stored_valid"] and conformance.get("import_counts") is not None
    )
    result = {"export_success": success, "conformance": conformance, "primary": None}
    if success:
        try:
            result.update(score_exports(prediction, reference, rules))
        except ScoringInputError as exc:
            result["semantic_unavailable_reason"] = str(exc)
    return result


def score_repair_pair(report_path: Path, reference: Path, rules: dict) -> dict:
    """Score existing accepted replay outputs, without replay or provider calls."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    eligible = (
        report.get("accepted_patch") is True
        and report.get("context_kind") == "immutable_pre_patch"
        and report.get("source", {}).get("sha256") == rules["source_sha256"]
    )
    result = {
        "eligible": eligible,
        "independent_runs": 0,
        "new_llm_calls": 0,
        "delta_f1": None,
        "delta_qualified_f1": None,
        "interpretation": "local effect of one saved patch, not an end-to-end no-repair ablation",
    }
    if not eligible:
        result["reason"] = (
            "Requires an accepted patch, immutable pre-patch context and the frozen source hash."
        )
        return result
    branches = {}
    for name in ("no_repair", "saved_patch"):
        original = report["branches"][name]
        branches[name] = {"export_success": False, "primary": None}
        if original.get("stage") == "export":
            branches[name] = assess_export(
                report_path.parent / name / "ocel2.sqlite", reference, rules
            )
    before, after = (
        set(report["branches"][name].get("blocking_codes", []))
        for name in ("no_repair", "saved_patch")
    )
    result.update(
        branches=branches,
        resolved_blocking_codes=sorted(before - after),
        newly_introduced_blocking_codes=sorted(after - before),
    )
    if all(branches[name]["primary"] is not None for name in branches):
        result["delta_f1"] = {
            category: (
                branches["saved_patch"]["primary"][category]["f1"]
                - branches["no_repair"]["primary"][category]["f1"]
            )
            if all(
                branches[name]["primary"][category]["f1"] is not None
                for name in branches
            )
            else None
            for category in branches["no_repair"]["primary"]
        }
        if all(branches[name].get("qualified") is not None for name in branches):
            result["delta_qualified_f1"] = {
                category: (
                    branches["saved_patch"]["qualified"][category]["f1"]
                    - branches["no_repair"]["qualified"][category]["f1"]
                )
                if all(
                    branches[name]["qualified"][category]["f1"] is not None
                    for name in branches
                )
                else None
                for category in branches["no_repair"]["qualified"]
            }
    return result


def load_profile(dataset: str, path: Path = PROFILE_PATH) -> dict:
    profile = yaml.safe_load(path.read_text(encoding="utf-8"))
    if profile["protocol"] != PROTOCOL or dataset not in profile["datasets"]:
        raise ScoringInputError("Unknown scoring protocol/dataset")
    rules = {**profile["common"], **profile["datasets"][dataset], "dataset": dataset}
    registry_path = rules.get("relation_equivalence_registry_path")
    if registry_path:
        registry_file = path.parent / registry_path
        registry = checked_registry(
            yaml.safe_load(registry_file.read_text(encoding="utf-8"))
        )
        rules["relation_equivalence_registry"] = registry.model_dump(mode="json")
    return rules


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        required=True,
        help="Dataset key declared in the selected scoring profile",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=PROFILE_PATH,
        help="Offline scoring profile (defaults to the frozen thesis profile)",
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prediction", type=Path)
    inputs.add_argument("--repair-report", type=Path)
    parser.add_argument("--external-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--equivalences",
        type=Path,
        help="Optional reviewed sensitivity registry; original strict scores remain reported",
    )
    args = parser.parse_args()
    rules = load_profile(args.dataset, args.profile)
    if args.equivalences:
        rules["relation_equivalence_registry"] = checked_registry(
            yaml.safe_load(args.equivalences.read_text(encoding="utf-8"))
        ).model_dump(mode="json")
    reference = args.external_root / args.dataset / "ground_truth.ocel2.sqlite"
    for name, path in (
        ("reference", reference),
        ("source", args.external_root / args.dataset / "source.sqlite"),
    ):
        if sha256(path) != rules[name + "_sha256"]:
            raise ScoringInputError(f"Frozen {name} hash mismatch")
    result = {"dataset": args.dataset}
    if args.repair_report:
        result.update(score_repair_pair(args.repair_report, reference, rules))
    else:
        result.update(assess_export(args.prediction, reference, rules))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(
        json.dumps(
            {"output": str(args.output), "export_success": result.get("export_success")}
        )
    )


if __name__ == "__main__":
    main()
