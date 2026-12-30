"""Consumer-only spelling resolution against an already authenticated allowlist."""


def known_citation_tokens(
    reference: str, available: set[str]
) -> tuple[str, ...] | None:
    """Never rewrite stored artifacts, infer IDs or strip punctuation."""
    if reference in available:
        return (reference,)
    tokens = reference.split()
    if len(tokens) < 2 or any(token not in available for token in tokens):
        return None
    # Exact IDs can contain spaces (e.g. inspected table names). If another
    # authenticated identifier spans tokens, splitting is ambiguous: reject.
    for identifier in available:
        words = identifier.split()
        if len(words) > 1 and any(
            tokens[index : index + len(words)] == words
            for index in range(len(tokens) - len(words) + 1)
        ):
            return None
    return tuple(tokens)


def unresolved_citations(references, available):
    return {
        reference
        for reference in references
        if known_citation_tokens(reference, available) is None
    }


def coverage_citation_allowlist(schema, catalog, runtime_ids=()):
    """Static inspected facts plus caller-authenticated runtime identifiers."""
    from app.evidence.schema_citations import schema_json_citation_aliases

    inspected_tables = {f"table:{table.name}" for table in schema.tables}
    known = {
        *catalog.available_evidence_ids,
        *catalog.available_summary_ids,
        *runtime_ids,
        *(f"column:{t.name}.{c.name}" for t in schema.tables for c in t.columns),
        *(
            identifier
            for t in schema.tables
            for identifier in t.metadata.get("evidence_ids", [])
            if not identifier.startswith("json:")
        ),
    }
    aliases = schema_json_citation_aliases(schema, known)
    return {
        identifier
        for identifier in known
        if (not identifier.startswith("table:") or identifier in inspected_tables)
        and (not identifier.startswith("json:") or identifier in aliases)
    } | set(aliases)


def component_citation_tokens(key, references, available):
    """Resolve only CoverageDecision fields; all other components stay strict."""
    for reference in references:
        if key.startswith("coverage_decision:"):
            # Unknown groups stay intact so the ordinary strict gate rejects
            # them; never selectively extract the known subset of a group.
            yield from known_citation_tokens(reference, available) or (reference,)
        else:
            yield reference
