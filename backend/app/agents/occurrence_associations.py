"""Bounded association recipes, not inferred business or occurrence identity."""

import math
import re


def occurrence_association_recipes(schema, selection, proposal=None):
    scope = set(selection.selected_candidate.relevant_tables)
    relations = [
        *getattr(schema, "foreign_keys", []),
        *[
            r
            for r in getattr(schema, "inferred_relations", [])
            if r.automatic_path_eligible
        ],
    ]
    relations = [r for r in relations if {r.source_table, r.target_table} <= scope]
    clocks = {}
    if proposal is not None:
        from app.validation.expression_joins import qualified_references

        for event in proposal.event_mappings:
            clocks.setdefault(event.source_table, set()).update(
                c
                for t, c in qualified_references(event.timestamp_expression)
                if t == event.source_table
            )
    else:
        for d in selection.selected_candidate.timestamp_dispositions:
            parts = d.evidence_id.split(":")
            if d.disposition == "mapped_to_event" and len(parts) == 3:
                clocks.setdefault(parts[1], set()).add(parts[2])
    recipes = []
    for anchor_name in sorted(clocks.keys() & scope):
        anchor = schema.get_table(anchor_name)
        # A shared container ID or clock alone cannot identify a measurement.
        if len(anchor.primary_key) < 3 or anchor.row_count == 0:
            continue
        anchor_edges = [r for r in relations if r.source_table == anchor_name]
        for other_name in sorted(scope - {anchor_name}):
            other = schema.get_table(other_name)
            if other.row_count == 0:
                continue
            other_edges = [r for r in relations if r.source_table == other_name]
            context = {}
            ambiguous = False
            for a in anchor_edges:
                for b in other_edges:
                    if (a.target_table, a.target_columns) == (
                        b.target_table,
                        b.target_columns,
                    ):
                        for left, right in zip(
                            a.source_columns, b.source_columns, strict=True
                        ):
                            if left in context and context[left] != right:
                                ambiguous = True
                            context[left] = right
            additional = [
                r
                for r in other_edges
                if r.target_table not in {a.target_table for a in anchor_edges}
            ]
            if (
                not context
                or not additional
                or ambiguous
                or len(set(context.values())) != len(context)
            ):
                continue
            alignment = _alignment(anchor, other, context)
            informative_keys = {
                c
                for c in anchor.primary_key
                if len({_value(r.get(c)) for r in anchor.sample_rows[:50]} - {None})
                >= 2
            }
            if (
                len(alignment) < 3
                or not clocks[anchor_name] <= alignment.keys()
                or not set(context) <= alignment.keys()
                or not informative_keys <= alignment.keys()
            ):
                continue
            matched = [
                row
                for row in other.sample_rows[:50]
                if any(
                    all(
                        _value(base.get(a)) == _value(row.get(b))
                        and _value(base.get(a)) is not None
                        for a, b in alignment.items()
                    )
                    for base in anchor.sample_rows[:50]
                )
            ]
            if not matched:
                continue
            left = list(alignment)
            right = [alignment[c] for c in left]
            recipes.append(
                {
                    "canonical_source_table": anchor_name,
                    "association_source_table": other_name,
                    "column_pairs": [
                        {"canonical_column": a, "association_column": b}
                        for a, b in alignment.items()
                    ],
                    "candidate_join_condition": " AND ".join(
                        f"{_qualified(anchor_name, a)} = {_qualified(other_name, b)}"
                        for a, b in alignment.items()
                    ),
                    "unmatched_primary_key_columns": [
                        c for c in anchor.primary_key if c not in alignment
                    ],
                    "additional_association_edges": [
                        {
                            "source_columns": r.source_columns,
                            "target_table": r.target_table,
                            "target_columns": r.target_columns,
                        }
                        for r in additional
                    ],
                    "matching_secondary_sample_rows": len(matched),
                    "sample_alignment_only": True,
                    "occurrence_identity_established": False,
                    "complete_source_coverage": False,
                    "verification_probes": [
                        {
                            "question_type": "candidate_key",
                            "tables": [anchor_name],
                            "columns": {anchor_name: left},
                            "expected_result_shape": "distribution",
                        },
                        *[
                            {
                                "question_type": kind,
                                "tables": [other_name, anchor_name],
                                "columns": {other_name: right, anchor_name: left},
                                "expected_result_shape": "relation_metrics",
                            }
                            for kind in ("source_overlap", "join_cardinality")
                        ],
                    ],
                    "instruction": (
                        "Verify the complete raw occurrence tuple and uniqueness "
                        "before linking these association rows to an existing "
                        "canonical event. Resolve every unmatched key dimension; "
                        "sample equality is only a hypothesis. Reuse the canonical "
                        "event's clock without asserting another clock unit. Preserve "
                        "all distinct associated object IDs using an E2O join path; "
                        "a deferred/duplicate secondary event must not discard its "
                        "object links. Keep unmatched or ambiguous rows explicit."
                    ),
                }
            )
            if len(recipes) >= 8:
                return recipes
    return recipes


def _alignment(anchor, other, context):
    alignment = dict(context)
    used = set(context.values())
    for name in anchor.primary_key:
        if name in alignment:
            continue
        values = {_value(row.get(name)) for row in anchor.sample_rows[:50]} - {None}
        candidates = []
        for column in other.columns:
            if column.name in used:
                continue
            observed = {
                _value(row.get(column.name)) for row in other.sample_rows[:50]
            } - {None}
            shared = values & observed
            tokens = _tokens(name) & _tokens(column.name)
            # Constant values require a column hint and still need full-tuple
            # verification; never align unrelated zero/flag columns by value alone.
            if shared and (len(shared) >= 2 or tokens):
                candidates.append((len(shared), len(tokens), column.name))
        candidates.sort(reverse=True)
        if candidates and (
            len(candidates) == 1 or candidates[0][:2] != candidates[1][:2]
        ):
            alignment[name] = candidates[0][2]
            used.add(candidates[0][2])
    return alignment


def _value(value):
    if isinstance(value, bool):
        return ("boolean", value)
    if isinstance(value, (int, float)):
        return ("number", value) if math.isfinite(value) else None
    if isinstance(value, str) and value:
        return ("text", value)
    return None


def _tokens(name):
    return set(re.findall(r"[a-z0-9]+", name.casefold())) - {"id", "ms", "uuid"}


def _qualified(table, column):
    return ".".join('"' + v.replace('"', '""') + '"' for v in (table, column))
