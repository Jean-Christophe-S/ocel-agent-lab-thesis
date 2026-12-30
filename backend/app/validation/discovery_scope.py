"""Data-backed scope opportunities, not a claim that every FK is one process."""

from app.domain.models import (
    ProcessCandidate,
    ProcessCandidateList,
    SchemaContext,
    SchemaEvidenceCatalog,
    TableInfo,
)
from app.validation.reference_connectivity import observed_reference_edges


def occupancy(table: TableInfo) -> str:
    if table.row_count is not None:
        return "populated" if table.row_count > 0 else "empty"
    if table.sample_rows or table.metadata.get("occupancy") == "populated":
        return "populated"
    return "unknown"


def connected_scopes(
    schema: SchemaContext, catalog: SchemaEvidenceCatalog
) -> list[list[str]]:
    # Empty/unknown tables cannot bridge two otherwise unrelated populated scopes.
    graph = {t.name: set() for t in schema.tables if occupancy(t) == "populated"}
    edges = [(fk.source_table, fk.target_table) for fk in schema.foreign_keys]
    edges += [
        (r.source_table, r.target_table)
        for r in catalog.inferred_relations
        if r.automatic_path_eligible and r.confidence == "high"
    ]
    edges += [
        (e["source_table"], e["target_table"]) for e in observed_reference_edges(schema)
    ]
    for left, right in edges:
        if left in graph and right in graph:
            graph[left].add(right)
            graph[right].add(left)
    time_tables = {
        e.source_table
        for e in catalog.timestamp_evidence
        if e.kind not in {"technical", "planned"}
    }
    scopes = []
    remaining = set(graph)
    while remaining:
        component, pending = set(), [min(remaining)]
        while pending:
            node = pending.pop()
            if node in component:
                continue
            component.add(node)
            pending.extend(graph[node] - component)
        remaining -= component
        if len(component) > 1 and component & time_tables:
            scopes.append(sorted(component))
    return scopes


def scope_gaps(
    schema: SchemaContext,
    catalog: SchemaEvidenceCatalog,
    candidates: ProcessCandidateList,
) -> list[dict]:
    gaps = []
    for component in connected_scopes(schema, catalog):
        needed = set(component)
        if any(needed <= set(c.relevant_tables) for c in candidates.candidates):
            continue
        covered = {t for c in candidates.candidates for t in c.relevant_tables}
        gaps.append(
            {
                "connected_populated_tables": component,
                "omitted_from_all_candidates": sorted(needed - covered),
                "reason": "No single candidate covers this populated connected scope. "
                "Propose a broader view or explain why it is not one process.",
            }
        )
    return gaps


def validate_scope_addition(
    candidate: ProcessCandidate,
    schema: SchemaContext,
    catalog: SchemaEvidenceCatalog,
    candidates: ProcessCandidateList,
) -> None:
    """An addition must close a known gap; never modify the existing candidates."""
    tables = set(candidate.relevant_tables)
    gaps = scope_gaps(schema, catalog, candidates)
    if not any(tables == set(g["connected_populated_tables"]) for g in gaps):
        raise ValueError(
            "Additional candidate must cover one known populated scope gap."
        )
    if not candidate.event_hints:
        raise ValueError("Additional candidate needs timestamp-grounded event hints.")
    timestamp_ids = {
        e.evidence_id: e for e in catalog.timestamp_evidence if e.source_table in tables
    }
    known = {(e.source_table, e.timestamp_column) for e in timestamp_ids.values()}
    for hint in candidate.event_hints:
        if (hint.source_table, hint.timestamp_column) not in known:
            raise ValueError("Additional candidate uses an unrecognized timestamp.")
    if set(candidate.possible_event_types) != {
        h.event_type for h in candidate.event_hints
    }:
        raise ValueError("Every added event type needs a concrete timestamp hint.")
    dispositions = {d.evidence_id: d for d in candidate.timestamp_dispositions}
    if not set(timestamp_ids) <= set(dispositions):
        raise ValueError("Additional candidate must account for all scope timestamps.")
    if not set(dispositions) <= {e.evidence_id for e in catalog.timestamp_evidence}:
        raise ValueError("Additional candidate cites unknown timestamp evidence.")
    for evidence_id, disposition in dispositions.items():
        if disposition.disposition != "mapped_to_event":
            continue
        evidence = next(
            e for e in catalog.timestamp_evidence if e.evidence_id == evidence_id
        )
        if not any(
            h.event_type == disposition.event_type
            and h.source_table == evidence.source_table
            and h.timestamp_column == evidence.timestamp_column
            for h in candidate.event_hints
        ):
            raise ValueError("Mapped dispositions must agree with event hints.")
    if candidate.name in {c.name for c in candidates.candidates}:
        raise ValueError(
            "Additional candidate must preserve existing named candidates."
        )
