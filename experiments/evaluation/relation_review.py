"""Small offline equivalence registry and method-blind relation review pool.

Equivalence changes wording, not evidence strength. Source-supported alternative
interpretations/additional facts are reviewed separately, never silently added to
the original oracle. No embeddings, fuzzy guesses, judges or provider calls.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict

from experiments.evaluation.semantic_alignment import (
    SemanticEquivalenceRegistry,
    normalize_label,
)


def checked_registry(payload):
    if not payload:
        return None
    registry = SemanticEquivalenceRegistry.model_validate(payload)
    for rule in registry.e2o_roles:
        labels = {
            normalize_label(x) for x in [rule.canonical_label, *rule.accepted_labels]
        }
        if "reference" in labels and len(
            labels & {"subject", "primary", "participant", "context"}
        ):
            raise ValueError(
                "A generic reference cannot be equivalent to a specific E2O role"
            )
    for rule in registry.o2o_relations:
        labels = [
            rule.canonical_forward_label,
            *rule.forward_labels,
            *rule.inverse_labels,
        ]
        if any(normalize_label(x) == "observed co reference" for x in labels):
            raise ValueError(
                "Neutral co-reference cannot alias a directed business predicate"
            )
    return registry


def canonical_role(role, registry, scope):
    if registry is None:
        return role
    match = registry.match_concept("e2o_roles", role, scope=scope)
    return match.canonical_label if match.status in {"exact", "registered"} else role


def canonical_relation(a, b, role, registry, scope):
    if registry is None:
        return a, b, role
    match = registry.match_o2o(
        role, source_object_concept=a[1], target_object_concept=b[1], scope=scope
    )
    if match.status != "registered":
        return a, b, role
    if match.direction == "inverse":
        a, b = b, a
    return a, b, match.canonical_forward_label


def review_pool(predicted, reference, scope="*"):
    """Group mismatches by aligned types/roles, with at most three source examples.

    No method/run IDs or scores enter the stable IDs. Pool the union from all
    evaluated methods before source-based review. Candidate groups are not facts
    accepted as correct; counts are descriptive, not a precision estimate.
    """
    groups = {}
    for family in ("qualified_e2o", "qualified_o2o"):
        expected = defaultdict(set)
        for a, b, role in reference[family]:
            expected[a, b].add(role)
        for (a, b, role), number in predicted[family].items():
            excess = number - reference[family].get((a, b, role), 0)
            if excess <= 0:
                continue
            direct = sorted(expected.get((a, b), set()))
            reverse = (
                sorted(expected.get((b, a), set())) if family == "qualified_o2o" else []
            )
            signature = (scope, family, a[1], b[1], role, tuple(direct), tuple(reverse))
            encoded = json.dumps(signature, ensure_ascii=False, separators=(",", ":"))
            key = hashlib.sha256(encoded.encode()).hexdigest()[:20]
            group = groups.setdefault(
                key,
                {
                    "group_id": key,
                    "dataset": scope,
                    "family": family,
                    "left_type": a[1],
                    "right_type": b[1],
                    "predicted_role": role,
                    "reference_direct_roles": direct,
                    "reference_reverse_roles": reverse,
                    "unmatched_count": 0,
                    "source_examples": [],
                    "decision": "pending",
                    "reviewer": "",
                    "source_evidence": [],
                    "rationale": "",
                },
            )
            group["unmatched_count"] += excess
            example = [a[0], b[0]]
            if (
                len(group["source_examples"]) < 3
                and example not in group["source_examples"]
            ):
                group["source_examples"].append(example)
    return sorted(groups.values(), key=lambda x: x["group_id"])


def merge_pools(reports):
    merged = {}
    for report in reports:
        for row in report.get("relation_review_pool", []):
            key = row["group_id"]
            if key not in merged:
                merged[key] = {**row, "source_examples": list(row["source_examples"])}
                continue
            merged[key]["unmatched_count"] += row["unmatched_count"]
            examples = merged[key]["source_examples"]
            for example in row["source_examples"]:
                if len(examples) < 3 and example not in examples:
                    examples.append(example)
    return [merged[key] for key in sorted(merged)]


def summarize_decisions(rows):
    allowed = {
        "pending",
        "equivalent",
        "valid_alternative",
        "unsupported",
        "unresolved",
    }
    summary = {key: 0 for key in sorted(allowed)}
    seen = set()
    for row in rows:
        if row["group_id"] in seen:
            raise ValueError("Duplicate review group")
        seen.add(row["group_id"])
        decision = row.get("decision", "pending")
        if decision not in allowed:
            raise ValueError("Unknown review decision")
        if decision not in {"pending", "unresolved"} and not all(
            row.get(key) for key in ("reviewer", "source_evidence", "rationale")
        ):
            raise ValueError(
                "A substantive review requires reviewer, source evidence and rationale"
            )
        summary[decision] += 1
    return {
        "group_counts": summary,
        "changes_original_scores": False,
        "interpretation": "Descriptive interpretation groups, not an estimated fact-level precision or recall",
    }


def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scores", nargs="+", type=Path)
    mode.add_argument("--decisions", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.scores:
        result = {
            "new_llm_calls": 0,
            "review_method": "method-blind union; full-source verification required",
            "groups": merge_pools(
                [json.loads(p.read_text(encoding="utf-8")) for p in args.scores]
            ),
        }
    else:
        result = summarize_decisions(
            json.loads(args.decisions.read_text(encoding="utf-8"))["groups"]
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
