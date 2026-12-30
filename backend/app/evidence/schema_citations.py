"""Exact syntactic aliases for already available inspected JSON evidence."""

from collections import defaultdict


def schema_json_citation_aliases(schema, available_ids):
    """Resolve table.column spelling only to an actual table:column handle.

    This grants neither new evidence nor proof. The exact source column must
    exist, its inspected JSON profile must carry the canonical source-scoped
    handle, and that handle must already be available to the caller. Ambiguous
    spellings are omitted; no case folding, partial matching, arbitrary metadata
    IDs or synthetic proof suffixes are accepted. The schema is never mutated.
    """
    candidates = defaultdict(set)
    available = set(available_ids)
    for table in schema.tables:
        columns = {column.name for column in table.columns}
        for profile in table.metadata.get("json_structure_profiles", []):
            if not isinstance(profile, dict):
                continue
            column = profile.get("column")
            if not isinstance(column, str) or column not in columns:
                continue
            canonical = f"json:{table.name}:{column}"
            if profile.get("evidence_id") != canonical or canonical not in available:
                continue
            if profile.get("status") == "budget_exhausted_or_query_failed":
                continue
            identity = (table.name, column, canonical)
            for reference in (canonical, f"json:{table.name}.{column}"):
                candidates[reference].add(identity)
    return {
        reference: next(iter(identities))[2]
        for reference, identities in candidates.items()
        if len(identities) == 1
    }
