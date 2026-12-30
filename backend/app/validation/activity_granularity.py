"""Report observed source distinctions without inventing activity semantics.

Column names select hypotheses, never prove a business activity. Variation must
also be observed. The guard is deliberately about information preservation;
ground-truth accuracy and the business meaning of opaque codes remain separate.
"""

import re
from collections import Counter

from app.domain.models import ValidationIssue

_ACTIVITY_NAMES = frozenset(
    {
        "event_type",
        "event_type_id",
        "event_name",
        "activity",
        "activity_type",
        "activity_code",
        "action",
        "action_type",
        "action_code",
        "operation_type",
        "operation_code",
        "transition_type",
        "transition_code",
        "phase_code",
        "milestone_code",
        "movement_code",
        "posting_code",
    }
)
_STATE_NAMES = frozenset(
    {"status", "status_code", "state", "state_code", "result", "result_code"}
)


def discriminator_role_hint(column_name):
    name = column_name.lower()
    if name in _ACTIVITY_NAMES:
        return "activity_hypothesis"
    if name in _STATE_NAMES:
        return "state_or_result_hypothesis"
    return None


def _source_grouping(table, column):
    """Only source annotations, never an agent rationale/name, justify grouping."""
    declaration = column.metadata.get("activity_semantics")
    if (
        isinstance(declaration, dict)
        and declaration.get("role")
        in {
            "event_attribute",
            "categorical_attribute",
            "state_attribute",
            "result_attribute",
        }
        and declaration.get("basis") == "source_documentation"
        and isinstance(declaration.get("source_reference"), str)
        and declaration["source_reference"].strip()
        and isinstance(declaration.get("grouping_rationale"), str)
        and declaration["grouping_rationale"].strip()
    ):
        return {
            "supported": True,
            "basis": "source_declared_attribute_role",
            "source_reference": declaration["source_reference"],
            "rationale": declaration["grouping_rationale"],
            "evidence_references": [f"column:{table.name}.{column.name}"],
        }
    description = column.description or ""
    # Explicit source prose can declare an attribute role. A name such as
    # "state_code", "unknown code", or merely "result" cannot do so.
    if re.search(
        r"\b(?:attribute|outcome|result|state)\b", description, re.I
    ) and re.search(
        r"\bnot\s+(?:(?:an?|the)\s+)?(?:event\s+)?activity(?:\s+discriminator)?\b",
        description,
        re.I,
    ):
        return {
            "supported": True,
            "basis": "explicit_source_description",
            "rationale": description,
            "evidence_references": [f"column:{table.name}.{column.name}"],
        }
    return {
        "supported": False,
        "reason": (
            "No source-declared grouping; names and unknown meaning are hypotheses."
        ),
    }


def _lookup_representation(schema, event, column):
    """A verified injective source label lookup preserves raw distinctions."""
    expression = event.activity_expression or ""
    if "select" not in expression.lower():
        return None
    from sqlglot import parse_one

    from app.domain.source_lookups import source_lookup_recipes
    from app.validation.schema_evidence import build_schema_evidence_catalog

    try:
        normalized = parse_one(expression, read="sqlite").sql(dialect="sqlite")
    except Exception:
        return None
    for recipe in source_lookup_recipes(
        schema, build_schema_evidence_catalog(schema), schema.table_names
    ):
        if recipe["purpose"] != "observed_activity_label_candidate" or (
            recipe["source_table"] != event.source_table
            or column not in recipe["source_key_columns"]
            or parse_one(recipe["activity_expression"], read="sqlite").sql(
                dialect="sqlite"
            )
            != normalized
        ):
            continue
        table_name, _, label = recipe["value_column"].partition(".")
        target = schema.get_table(table_name)
        target_column = next(c for c in target.columns if c.name == label)
        row_count = target.row_count
        profile = target_column.profile
        # Complete cardinality/profile evidence or all target rows are needed;
        # two sampled labels alone do not prove that other IDs cannot collapse.
        complete_unique_profile = (
            row_count is not None
            and row_count > 0
            and profile is not None
            and profile.null_count == 0
            and profile.distinct_count == row_count
        )
        sampled_rows = target.sample_rows or []
        sample_keys = {
            tuple(row.get(key) for key in target.primary_key) for row in sampled_rows
        }
        sample_labels = {
            row[label] for row in sampled_rows if isinstance(row.get(label), str)
        }
        complete_unique_rows = (
            row_count is not None
            and row_count > 0
            and target.primary_key
            and len(sample_keys) == len(sample_labels) == row_count
            and None not in sample_labels
            and all(None not in key for key in sample_keys)
        )
        observed_labels = {
            value
            for item in target.metadata.get("activity_discriminator_profiles", [])
            if isinstance(item, dict) and item.get("column") == label
            for value in item.get("sample_values", [])
            if isinstance(value, str) and value
        }
        # Even a bounded distinct-value profile proves injectivity if its
        # observed distinct labels exhaust the independently known total rows.
        # A lower bound/unknown total cannot establish this conclusion.
        complete_distinct_observations = (
            row_count is not None
            and row_count > 0
            and len(observed_labels) == row_count
            and not target.metadata.get("row_count_is_lower_bound", False)
        )
        if (
            complete_unique_profile
            or complete_unique_rows
            or complete_distinct_observations
        ):
            return {
                "supported": True,
                "basis": "injective_source_label_lookup",
                "evidence_references": recipe["evidence_references"],
                "rationale": (
                    "Functional source lookup with distinct non-null labels for "
                    "every target identity; no business meaning inferred."
                ),
            }
    return None


def observed_discriminators(table):
    """Return bounded, source-observed hypotheses, including partial samples."""
    profiles = {
        p.get("column"): p
        for p in table.metadata.get("activity_discriminator_profiles", [])
        if isinstance(p, dict)
    }
    result = []
    for column in table.columns:
        profile = profiles.get(column.name, {})
        role = discriminator_role_hint(column.name)
        # Explicit profiling annotations may identify an anonymized column.
        # An annotation still needs actual observed variation to create work.
        role = profile.get("role_hint", role)
        if role not in {"activity_hypothesis", "state_or_result_hypothesis"}:
            continue
        values = {
            str(row[column.name])
            for row in table.sample_rows or []
            if row.get(column.name) is not None
        }
        values.update(str(v) for v in profile.get("sample_values", []) if v is not None)
        if len(values) < 2:
            continue
        result.append(
            {
                "column": column.name,
                "source": table.name + "." + column.name,
                "role_hint": role,
                "role_is_hypothesis": True,
                "requires_activity_decision": (
                    role == "activity_hypothesis"
                    or column.name.lower().endswith("_code")
                ),
                "source_grouping_evidence": _source_grouping(table, column),
                "sample_values": sorted(values)[:32],
                "observed_distinct_value_count": len(values),
                "complete": profile.get("complete") is True,
                "evidence_references": [
                    "column:" + table.name + "." + column.name,
                    *([profile["evidence_id"]] if profile.get("evidence_id") else []),
                ],
            }
        )
    return result


def _direct_column(expression, table, column):
    """Do not mistake CASE/coalescing/hashing for lossless raw preservation."""
    token = r'(?:"{0}"|`{0}`|\[{0}\]|{0})'
    pattern = (
        token.format(re.escape(table)) + r"\s*\.\s*" + token.format(re.escape(column))
    )
    return re.fullmatch(pattern, (expression or "").strip()) is not None


def _abstraction_columns(table, decision):
    """Resolve only inspected simple or fully qualified own-source columns."""
    if decision is None:
        return {}
    return {
        reference: next(
            (
                column.name
                for column in table.columns
                if reference == column.name
                or _direct_column(reference, table.name, column.name)
            ),
            None,
        )
        for reference in decision.discriminator_columns
    }


def _contextual_raw_column(expression, table, column):
    """Recognize only an injective literal wrapper around one untouched code.

    The label adds source context, not a code dictionary. Repeated columns,
    functions, CASE, casts and other columns cannot certify preservation.
    """
    if not expression:
        return False
    from sqlglot import exp, parse_one

    try:
        parsed = parse_one(expression, read="sqlite")
    except Exception:
        return False

    def parts(node):
        if isinstance(node, exp.Paren):
            return parts(node.this)
        if isinstance(node, exp.DPipe):
            return [*parts(node.this), *parts(node.expression)]
        return [node]

    leaves = parts(parsed)
    raw_columns = [node for node in leaves if isinstance(node, exp.Column)]
    return (
        len(leaves) >= 2
        and len(raw_columns) == 1
        and _direct_column(raw_columns[0].sql(dialect="sqlite"), table, column)
        and all(
            node is raw_columns[0]
            or (isinstance(node, exp.Literal) and node.is_string)
            for node in leaves
        )
        and any(
            isinstance(node, exp.Literal) and bool(node.this.strip())
            for node in leaves
        )
    )


def activity_preservation_report(schema, blueprint):
    items = []
    for event in blueprint.event_mappings:
        if event.source_table not in schema.table_names:
            continue
        table = schema.get_table(event.source_table)
        abstraction_columns = set(
            _abstraction_columns(table, event.activity_abstraction).values()
        )
        raw_attributes = {
            column.name
            for column in table.columns
            if any(
                attr.target_scope == "event"
                and attr.target_type == event.event_type
                and _direct_column(attr.source_expression, table.name, column.name)
                for attr in blueprint.attribute_mappings
            )
        }
        for observed in observed_discriminators(table):
            column = observed["column"]
            representation = None
            if _direct_column(event.activity_expression, table.name, column):
                status = "raw_activity_preserved"
            elif column in raw_attributes and _contextual_raw_column(
                event.activity_expression, table.name, column
            ):
                status = "contextual_raw_activity_preserved"
                representation = {
                    "basis": "literal_context_with_untouched_raw_code",
                    "business_meaning": "unverified",
                    "raw_attribute_preserved": True,
                }
            elif column in raw_attributes:
                representation = _lookup_representation(schema, event, column)
                status = (
                    "attribute_with_explicit_abstraction"
                    if (
                        representation
                        or observed["source_grouping_evidence"]["supported"]
                    )
                    and event.activity_abstraction
                    and column in abstraction_columns
                    else "source_lookup_distinctions_preserved"
                    if representation
                    else "attribute_with_unproven_abstraction"
                    if event.activity_abstraction
                    and column in abstraction_columns
                    else "raw_attribute_preserved"
                )
            else:
                status = "unpreserved"
            items.append(
                {
                    "item_id": f"activity:{event.event_type}:{table.name}.{column}",
                    "event_type": event.event_type,
                    "status": status,
                    "representation_support": representation,
                    "abstraction_rationale": (
                        event.activity_abstraction.rationale
                        if event.activity_abstraction
                        and column in abstraction_columns
                        else None
                    ),
                    **observed,
                }
            )
    counts = dict(Counter(item["status"] for item in items))
    return {
        "status": (
            "no_observed_discriminators"
            if not items
            else "review_required"
            if counts.get("unpreserved", 0)
            or counts.get("attribute_with_unproven_abstraction", 0)
            else "preserved"
        ),
        "counts": counts,
        "items": items,
        "interpretation": (
            "Observed source distinctions are checked per event mapping. Names and "
            "sample variation are hypotheses, not proof of activity semantics. "
            "Keeping a raw event attribute preserves data but does not add "
            "DFG activities."
        ),
        "limitations": [
            "Profiles are bounded; unobserved values may exist.",
            "Raw codes retain identity, not verified business meanings.",
            "Arbitrary expressions and filters are not proof of lossless preservation.",
        ],
    }


def activity_preservation_work(schema, blueprint=None, selection=None):
    """A compact initial or revision planning contract with no source mutation."""
    if blueprint is not None:
        return activity_preservation_report(schema, blueprint)
    scope = (
        set(selection.selected_candidate.relevant_tables)
        if selection
        else set(schema.table_names)
    )
    items = [
        item
        for table in schema.tables
        if table.name in scope and table.row_count != 0
        for item in observed_discriminators(table)
    ]
    return {
        "items": items,
        "instruction": (
            "Preserve evidenced source distinctions using raw activity_expression, "
            "or a readable literal source-context prefix/suffix concatenated with "
            "exactly one untouched discriminator column, also kept as a raw event "
            "attribute. This does not decode its business meaning. Only "
            "source-declared grouping or an injective source label lookup "
            "supports an abstraction. A raw attribute and an agent rationale alone "
            "do not justify coarse activity labels. Plain unchosen outcomes remain "
            "informational; raw labels do not prove business activity meanings."
        ),
    }


def activity_preservation_issues(schema, blueprint):
    issues = []
    grouped = {}
    for item in activity_preservation_report(schema, blueprint)["items"]:
        explicit = item["abstraction_rationale"] is not None
        # Do not turn every plain outcome into an activity. Coded candidates and
        # explicitly chosen discriminators cannot escape review by deleting the
        # agent's abstraction annotation while retaining a coarse activity.
        if not item["requires_activity_decision"] and not explicit:
            continue
        if item["status"] == "attribute_with_unproven_abstraction":
            issues.append(
                _issue(
                    "activity_abstraction_unproven:" + item["item_id"],
                    "activity_abstraction_unproven",
                    "The coarse activity has no source-supported grouping. "
                    "Unknown code meaning, a name hint and a preserved raw "
                    "attribute do not justify collapsing observed distinctions. "
                    "Use the qualified raw activity_expression unless actual "
                    "source grouping or an injective label lookup is supplied.",
                    [item],
                )
            )
            continue
        if item["status"] == "unpreserved":
            grouped.setdefault(item["event_type"], []).append(item)
        elif item["status"] == "raw_attribute_preserved":
            issues.append(
                _issue(
                    "activity_abstraction_undocumented:" + item["item_id"],
                    "activity_abstraction_undocumented",
                    "Raw activity codes survive as attributes, but the coarse "
                    "activity choice needs source-supported grouping and an "
                    "explicit abstraction. Otherwise retain raw activity labels.",
                    [item],
                )
            )
    for event_type, items in grouped.items():
        issues.append(
            _issue(
                "activity_discriminator_unused:" + event_type,
                "activity_discriminator_unused",
                "Observed activity-code distinctions would disappear. Preserve "
                "their raw labels or event attributes with source-supported grouping; "
                "do not invent code meanings.",
                items,
            )
        )
    for event in blueprint.event_mappings:
        decision = event.activity_abstraction
        if not decision or event.source_table not in schema.table_names:
            continue
        table = schema.get_table(event.source_table)
        invalid = []
        for supplied, name in _abstraction_columns(table, decision).items():
            if name is not None and any(
                attr.target_scope == "event"
                and attr.target_type == event.event_type
                and _direct_column(attr.source_expression, table.name, name)
                for attr in blueprint.attribute_mappings
            ):
                continue
            # Invalid annotations are actionable controller work as well as
            # validator findings. Keep the supplied reference; never silently
            # replace an unknown/foreign expression with an inspected column.
            source = table.name + "." + (name or supplied)
            invalid.append(
                {
                    "item_id": f"activity:{event.event_type}:{source}",
                    "event_type": event.event_type,
                    "source": source,
                    "column": name,
                    "supplied_column": supplied,
                    "columns": [supplied],
                    "known_source_column": name is not None,
                }
            )
        if invalid:
            issues.append(
                _issue(
                    "activity_abstraction_invalid:" + event.event_type,
                    "activity_abstraction_invalid",
                    "An abstraction decision must retain every cited discriminator "
                    "as a raw event attribute.",
                    invalid,
                )
            )
    return issues


def _issue(issue_id, code, message, items):
    return ValidationIssue(
        issue_id=issue_id,
        code=code,
        message=message,
        category="blueprint_consistency_validation",
        severity="error",
        stage="agent3_blueprint",
        affected_artifact="extraction_blueprint",
        observed={"items": items},
        likely_root_cause="agent3_mapping",
        suggested_repair_target="agent3_blueprint",
        affected_mapping_ids=["event_mapping:" + item["event_type"] for item in items],
        supported_repair_strategies=["targeted_llm_patch", "human_review"],
        suggested_fix=(
            "Set the affected event activity_expression to its qualified raw "
            "discriminator column without inventing a code dictionary. Retain "
            "raw attributes. Source-declared grouping may be used only when "
            "provided in inspected column annotations, not inferred from names "
            "or asserted by the model."
        ),
        evidence=[
            {
                "evidence_type": "source_schema",
                "source_artifact": "schema_context",
                "value": {"items": items, "confidence": "medium"},
            }
        ],
        blocking=True,
    )
