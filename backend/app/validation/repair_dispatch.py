"""Dispatch semantic repair only when the inspected source permits a real patch.

An admissible proposal is not a proven business interpretation. Unresolved
advisories stay in validation; this preflight never accepts or removes findings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from app.domain.models import (
    ExtractionBlueprint,
    SchemaContext,
    SchemaEvidenceCatalog,
    TimeContract,
    ValidationIssue,
)
from app.evidence.registry import trusted_probe_ids
from app.validation.expression_joins import qualified_references
from app.validation.repair_taxonomy import blueprint_repair_decision
from app.validation.schema_evidence import build_schema_evidence_catalog
from app.validation.timestamps import normalize_timestamp, parse_timestamp


@dataclass(frozen=True)
class RepairDispatch:
    actionable: bool
    reason: str
    eligible_item_ids: tuple[str, ...] = ()

    def audit(self, issue: ValidationIssue) -> dict:
        return {"issue_id": issue.issue_id, "code": issue.code, **asdict(self)}


def semantic_repair_dispatch(
    issue: ValidationIssue,
    schema: SchemaContext,
    blueprint: ExtractionBlueprint,
    *,
    catalog: SchemaEvidenceCatalog | None = None,
) -> RepairDispatch:
    """Separate feasible source-bound changes from general semantic advisories."""
    catalog = catalog or build_schema_evidence_catalog(schema)
    observed = issue.observed if isinstance(issue.observed, dict) else {}
    if issue.code == "candidate_event_missing_in_blueprint":
        grounded = any(
            _event_hint_supported(hint, schema, catalog)
            for hint in _dict_items(observed.get("event_hints"))
            if hint.get("event_type") == observed.get("event_type")
        )
        return RepairDispatch(
            grounded,
            "A candidate hint supplies an inspected timestamp and source key."
            if grounded
            else "Candidate labels alone provide no executable event source or clock.",
        )
    if issue.code == "candidate_object_missing_in_blueprint":
        return RepairDispatch(
            False,
            "A candidate object label alone does not establish its source identity; "
            "source-bound table/reference findings are assessed independently.",
        )
    if issue.code in {
        "attribute_scope_suspicious",
        "attribute_scope_rationale_missing",
        "attribute_temporal_behavior_unresolved",
        "e2o_relation_potentially_overbroad",
        "o2o_predicate_generic",
    }:
        return RepairDispatch(
            False,
            "A scope, history or predicate advisory has no independently grounded "
            "replacement; keep it visible instead of requesting warning acceptance.",
        )
    if issue.code.startswith("semantic_") and issue.code.endswith("_unaccounted"):
        eligible = tuple(
            item["item_id"]
            for item in _dict_items(observed.get("items"))
            if isinstance(item.get("item_id"), str)
            and _coverage_item_supported(item, schema, blueprint, catalog)
        )
        return RepairDispatch(
            bool(eligible),
            "Supplied items have an inspected owner/source key or admissible relation."
            if eligible
            else "No supplied coverage item has a supported executable addition; "
            "further source investigation is required.",
            eligible,
        )
    # Other supported findings concern concrete existing components, compiler
    # errors or registered paths. Existing taxonomy, allowlists and quality gates
    # still decide whether their proposal can be applied.
    decision = blueprint_repair_decision(
        issue, schema_context=schema, blueprint=blueprint
    )
    return RepairDispatch(decision.automatic, decision.reason)


def focused_repair_issue(
    issue: ValidationIssue, dispatch: RepairDispatch
) -> ValidationIssue:
    """Supply eligible items, preserving full accounting counts and issue identity."""
    if not dispatch.eligible_item_ids:
        return issue
    eligible = set(dispatch.eligible_item_ids)
    observed = dict(issue.observed)
    items = [
        i for i in _dict_items(observed.get("items")) if i.get("item_id") in eligible
    ]
    observed["items"] = items
    observed["repair_eligible_item_ids"] = sorted(eligible)
    evidence = []
    for entry in issue.evidence:
        if isinstance(entry.value, dict) and "items" in entry.value:
            entry = entry.model_copy(update={"value": {**entry.value, "items": items}})
        evidence.append(entry)
    return issue.model_copy(update={"observed": observed, "evidence": evidence})


def _event_hint_supported(hint, schema, catalog) -> bool:
    table, column = hint.get("source_table"), hint.get("timestamp_column")
    if table not in schema.table_names or not isinstance(column, str):
        return False
    source = schema.get_table(table)
    if not source.primary_key or not _has_rows(source):
        return False
    return any(
        item.source_table == table
        and item.timestamp_column == column
        and item.evidence_level in {"high", "medium"}
        and item.non_null_count != 0
        and _usable_clock(item, schema)
        for item in catalog.timestamp_evidence
    )


def _usable_clock(item, schema):
    """A clock label or epoch magnitude does not establish a conversion contract."""
    contracts = schema.metadata.get("declared_time_contracts", {})
    declaration = (
        contracts.get(f"{item.source_table}.{item.timestamp_column}")
        if isinstance(contracts, dict)
        else None
    )
    if declaration:
        try:
            contract = TimeContract.model_validate(declaration)
        except ValueError:
            return False
        return all(
            normalize_timestamp(value, contract.model_dump_json()) is not None
            for value in item.sample_values
            if value is not None
        )
    samples = [value for value in item.sample_values if value is not None]
    if not samples:
        return False
    try:
        for value in samples:
            parse_timestamp(value)
    except ValueError:
        return False
    return True


def _coverage_item_supported(item, schema, blueprint, catalog) -> bool:
    kind = item.get("kind")
    if kind == "attribute":
        source = item.get("source", "")
        if not isinstance(source, str):
            return False
        table_name, separator, column_name = source.partition(".")
        if not separator or table_name not in schema.table_names:
            return False
        table = schema.get_table(table_name)
        column = next((c for c in table.columns if c.name == column_name), None)
        if column is None or not _has_rows(table):
            return False
        if "json" in column.data_type.casefold() or any(
            p.get("column") == column_name
            for p in _dict_items(table.metadata.get("json_structure_profiles"))
        ):
            return False
        # Literal scalar fields may remain on the observed source event or on a
        # directly keyed source object as a static/snapshot value. Expanded JSON
        # reference objects do not establish ownership of every source-row field.
        return any(
            e.source_table == table_name for e in blueprint.event_mappings
        ) or any(
            o.source_table == table_name
            and not o.reference_sources
            and table.primary_key
            and set(qualified_references(o.object_id_expression))
            == {(table_name, key) for key in table.primary_key}
            for o in blueprint.object_mappings
        )
    if kind == "relation" and item.get("basis") == "observed_embedded_reference":
        event = next(
            (
                e
                for e in blueprint.event_mappings
                if e.event_type == item.get("event_type")
            ),
            None,
        )
        obj = next(
            (
                o
                for o in blueprint.object_mappings
                if o.object_type == item.get("object_type")
            ),
            None,
        )
        if event is None or obj is None:
            return False
        return any(
            s.source_table == event.source_table
            and f"{s.source_table}.{s.json_column}" == item.get("source")
            and s.array_path == item.get("array_path")
            and (
                s.value_prefix is None
                or str(item.get("value_prefix", "")).startswith(s.value_prefix)
            )
            and item.get("evidence_id")
            in {
                f"column:{s.source_table}.{s.json_column}",
                *(
                    p["evidence_id"]
                    for p in catalog.json_structure_evidence
                    if p.get("source_table") == s.source_table
                    and p.get("column") == s.json_column
                    and "evidence_id" in p
                ),
                *trusted_probe_ids(
                    schema,
                    source_table=s.source_table,
                    source_column=s.json_column,
                ),
            }
            for s in obj.reference_sources
        )
    if kind in {"relation", "table"}:
        if kind == "relation":
            endpoints = (item.get("source_table"), item.get("target_table"))
        else:
            name = item.get("source")
            if name not in schema.table_names:
                return False
            table = schema.get_table(name)
            if not _has_rows(table) or not table.primary_key:
                return False
            mapped = {
                m.source_table
                for m in [*blueprint.object_mappings, *blueprint.event_mappings]
            }
            return any(
                _safe_path(catalog, name, target) for target in mapped if target != name
            )
        if any(name not in schema.table_names for name in endpoints):
            return False
        return _safe_path(catalog, *endpoints)
    # A sampled literal family is not yet a stable business object identity.
    # A generic unused timestamp is not yet an observed process occurrence.
    return False


def _safe_path(catalog, source, target):
    return any(
        p.shortest_path
        and p.equal_shortest_path_count == 1
        and p.automatic_repair_eligible
        and not p.ambiguous
        and not p.potential_fan_out_risk
        for p in catalog.paths_between(source, target)
    )


def _has_rows(table):
    if table.row_count is not None:
        return table.row_count > 0
    return bool(table.sample_rows)


def _dict_items(value):
    return (
        [item for item in value if isinstance(item, dict)]
        if isinstance(value, list)
        else []
    )
