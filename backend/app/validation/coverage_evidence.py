"""Compile unresolved source accounting into bounded, schema-grounded questions."""

from app.domain.models import SchemaContext, ValidationIssue
from app.evidence.models import EvidenceNeed, EvidenceStage
from app.evidence.signatures import stable_signature

COVERAGE_EVIDENCE_CODES = frozenset(
    {
        "semantic_table_unaccounted",
        "semantic_reference_unaccounted",
        "semantic_relation_unaccounted",
        "semantic_event_unaccounted",
        "semantic_attribute_unaccounted",
        "activity_discriminator_unused",
        "activity_abstraction_undocumented",
        "activity_abstraction_unproven",
        "activity_abstraction_invalid",
    }
)


def coverage_evidence_needs(
    issue: ValidationIssue,
    schema: SchemaContext | None,
    *,
    stage: EvidenceStage = EvidenceStage.VALIDATION,
    item_attempts: dict[str, int] | None = None,
) -> list[EvidenceNeed]:
    if schema is None or issue.code not in COVERAGE_EVIDENCE_CODES:
        return []
    observed = issue.observed if isinstance(issue.observed, dict) else {}
    needs = []
    seen = {}
    items = observed.get("items", [])
    if item_attempts:
        items = sorted(items, key=lambda item: item_attempts.get(item["item_id"], 0))
    for item in items:
        if item.get("kind") == "relation" and item.get("basis") != (
            "observed_embedded_reference"
        ):
            relation_need = _relation_need(item, schema, stage)
            if relation_need is not None:
                needs.append(relation_need)
            continue
        focus = None
        source = item.get("source", "")
        table_name, _, column = source.partition(".")
        if table_name not in schema.table_names:
            continue
        table = schema.get_table(table_name)
        known = schema.column_names(table_name)
        kind = "activity" if issue.code.startswith("activity_") else item.get("kind")
        if kind == "table":
            # Keep row context together for composite clocks, activity and references.
            columns = [c for c in table.primary_key if c in known]
            important = [
                p.get("column")
                for key in (
                    "json_structure_profiles",
                    "activity_discriminator_profiles",
                )
                for p in table.metadata.get(key, [])
            ]
            important.extend(
                p.get(key)
                for p in table.metadata.get("composite_time_candidates", [])
                for key in ("date_column", "time_column")
            )
            columns.extend(c for c in important if c in known and c not in columns)
            columns.extend(c for c in known if c not in columns)
            columns = columns[:16]
            question_type, shape = "value_diverse_sample", "rows"
        elif kind == "reference" or (
            kind == "relation" and item.get("basis") == "observed_embedded_reference"
        ):
            columns = [column] if column in known else []
            question_type, shape = "json_profile", "distribution"
            if item.get("needs_focused_identity_probe"):
                from app.evidence.focused_reference import observed_reference_focus

                try:
                    focus = observed_reference_focus(
                        schema,
                        table_name,
                        column,
                        {
                            "array_path": item["array_path"],
                            "value_prefix": item["value_prefix"],
                        },
                    )
                except ValueError:
                    continue
        elif kind == "event":
            columns = [column] if column in known else []
            for pair in table.metadata.get("composite_time_candidates", []):
                pair_columns = [pair["date_column"], pair["time_column"]]
                if column in pair_columns:
                    columns.extend(
                        c for c in pair_columns if c in known and c not in columns
                    )
            question_type, shape = "timestamp_profile", "distribution"
        elif kind in {"attribute", "activity"}:
            columns = [column] if column in known else []
            question_type, shape = "top_values", "distribution"
        else:
            continue
        key = (table_name, question_type, tuple(columns))
        if focus is not None:
            key += (focus.array_path, focus.value_prefix)
        if not columns:
            continue
        if key in seen:
            batch = seen[key].decision_item_ids
            if item["item_id"] not in batch and len(batch) < 24:
                batch.append(item["item_id"])
            continue
        need_id = "coverage-" + stable_signature(key).removeprefix("sha256:")[:24]
        needs.append(
            EvidenceNeed(
                need_id=need_id,
                stage=stage,
                requesting_component="source_coverage",
                question_type=question_type,
                tables=[table_name],
                columns={table_name: columns},
                decision_item_ids=[item["item_id"]],
                reference_focus=focus,
                question=(
                    f"What bounded literal IDs occur for {focus.value_prefix} at "
                    f"{source}:{focus.array_path}? Check whether the earlier singleton "
                    "was a sampling limitation; do not infer business meaning."
                    if focus is not None
                    else "What source values support a mapping or an explicit "
                    f"unresolved/excluded decision for {item['item_id']}? "
                    "Check clocks, identities, activity and references together."
                ),
                rationale=issue.message,
                triggering_issue_ids=[issue.issue_id],
                decision_to_support=(
                    "Examine bounded IDs of the observed rare family before "
                    "deciding identity support. A singleton is not a source count."
                    if focus is not None
                    else "Extend mappings or document the remaining source limitation."
                ),
                expected_result_shape=shape,
                priority="high",
                blocking=issue.blocking
                if issue.code.startswith("activity_")
                else False,
            )
        )
        seen[key] = needs[-1]
    return needs


def _relation_need(item, schema, stage):
    """Only an exact inspected relation can schedule its typed key probe."""
    source, target = item.get("source_table"), item.get("target_table")
    left, right = item.get("source_columns"), item.get("target_columns")
    if item.get("inventory_kind") == "json_family_pair":
        from app.evidence.models import JsonReferencePairFocus

        if source not in schema.table_names or not left or len(left) != 1:
            return None
        if left[0] not in schema.column_names(source):
            return None
        focus = JsonReferencePairFocus(
            array_path=item.get("array_path", "$"),
            left_value_prefix=item["source_prefix"],
            right_value_prefix=item["target_prefix"],
        )
        key = (
            source,
            left[0],
            focus.array_path,
            focus.left_value_prefix,
            focus.right_value_prefix,
            "value_cooccurrence",
        )
        return EvidenceNeed(
            need_id="coverage-" + stable_signature(key).removeprefix("sha256:")[:24],
            stage=stage,
            requesting_component="source_coverage",
            question_type="value_cooccurrence",
            tables=[source],
            columns={source: left},
            reference_pair_focus=focus,
            expected_result_shape="relation_metrics",
            question=("Which exact family IDs share a source row, "
                      "with what multiplicity?"),
            rationale=("Verify this selected association without pairing "
                       "an entire JSON list."),
            decision_to_support=(
                "Review exact same-row pairs, ambiguity and observed dependency; "
                "a partial profile cannot prove global cardinality, direction "
                "or a persistent business relation."
            ),
            decision_item_ids=[item["item_id"]],
            blocking=False,
        )
    if item.get("inventory_kind") == "scalar_pair" and source == target:
        columns = list(dict.fromkeys([*(left or []), *(right or [])]))
        if (
            source not in schema.table_names
            or len(columns) != 2
            or not set(columns) <= set(schema.column_names(source))
        ):
            return None
        # Keep endpoints in the same returned source row. Independent top-value
        # lists destroy the pair binding; no unrestricted SQL is admitted here.
        key = (source, tuple(columns), "value_diverse_sample")
        return EvidenceNeed(
            need_id="coverage-" + stable_signature(key).removeprefix("sha256:")[:24],
            stage=stage,
            requesting_component="source_coverage",
            question_type="value_diverse_sample",
            tables=[source],
            columns={source: columns},
            expected_result_shape="rows",
            question=(
                "Which inspected scalar endpoint IDs are paired in the same source row?"
            ),
            rationale=(
                "Review the bridge endpoint values rather than its row primary key."
            ),
            decision_to_support=(
                "Verify literal source pairs and their existing object identities; "
                "samples do not prove complete coverage or a business predicate."
            ),
            decision_item_ids=[item["item_id"]],
            blocking=False,
        )
    if (
        source not in schema.table_names
        or target not in schema.table_names
        or source == target
        or not left
        or not right
        or len(left) != len(right)
    ):
        return None
    relations = [
        *schema.foreign_keys,
        *[r for r in schema.inferred_relations if r.automatic_path_eligible],
    ]
    if not any(
        (r.source_table, r.target_table, r.source_columns, r.target_columns)
        == (source, target, left, right)
        for r in relations
    ):
        return None
    if not set(left) <= set(schema.column_names(source)) or not set(right) <= set(
        schema.column_names(target)
    ):
        return None
    key = (source, target, tuple(left), tuple(right), "relation_coverage")
    return EvidenceNeed(
        need_id="coverage-" + stable_signature(key).removeprefix("sha256:")[:24],
        stage=stage,
        requesting_component="source_coverage",
        question_type="relation_coverage",
        tables=[source, target],
        columns={source: left, target: right},
        expected_result_shape="relation_metrics",
        question="How many source keys preserve this inspected object association?",
        rationale=(
            "A deferred clock or duplicate event representation does not remove "
            "the source's object associations. Inspect the exact relation keys."
        ),
        decision_to_support=(
            "Preserve grounded object links through the canonical occurrence or "
            "an object relation, or record an evidence-backed item decision. "
            "Do not create extra events merely to retain links. Exact raw tuple "
            "joins do not require assigning a second clock unit; matching names "
            "or timestamps alone never establishes occurrence identity."
        ),
        decision_item_ids=[item["item_id"]],
        blocking=False,
    )
