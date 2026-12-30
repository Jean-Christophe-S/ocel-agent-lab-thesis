"""Bounded identity-alias options from inspected raw IDs, never automatic merges."""

from app.agents.o2o_endpoint_closure import _safe_profiles
from app.domain.source_identity import source_key_expression
from app.validation.o2o_inventory import _known_identities


def identity_alias_work(
    schema, proposal=None, selection=None, *, maximum_candidates=24
):
    """Require an existing exact scalar-PK owner and actual reference-ID overlap."""
    maximum_candidates = min(24, max(0, maximum_candidates))
    mappings = proposal.object_mappings if proposal is not None else []
    scope = (
        set(selection.selected_candidate.relevant_tables)
        if selection is not None
        else {obj.source_table for obj in mappings}
        | {source.source_table for obj in mappings for source in obj.reference_sources}
    )
    tables = {table.name: table for table in schema.tables if table.name in scope}
    targets, _ = _known_identities(list(tables.values()))
    scalar_samples = {(table, column): values for table, column, values in targets}
    _, references = _safe_profiles(schema, scope)
    owners = []
    for obj in mappings:
        table = tables.get(obj.source_table)
        if (
            table is None
            or len(table.primary_key) != 1
            or any(
                column.data_type.upper() in {"BLOB", "JSON", "JSONB"}
                for column in table.columns
                if column.name in table.primary_key
            )
            or obj.reference_sources
            or getattr(obj, "identity_alias_of", None)
            or obj.object_id_expression.strip()
            != source_key_expression(obj.source_table, table.primary_key)
        ):
            continue
        column = table.primary_key[0]
        samples = scalar_samples.get((table.name, column), set())
        if samples:
            owners.append((obj, column, samples))

    candidates = []
    for alias in sorted(mappings, key=lambda obj: obj.object_type):
        if (
            not alias.reference_sources
            or getattr(alias, "identity_alias_of", None)
            or any(
                source.source_table not in tables for source in alias.reference_sources
            )
            or any(
                source.json_column not in schema.column_names(source.source_table)
                for source in alias.reference_sources
            )
        ):
            continue
        for owner, column, samples in sorted(
            owners, key=lambda item: item[0].object_type
        ):
            shared = set()
            evidence = {
                f"column:{owner.source_table}.{column}",
                *(
                    f"column:{source.source_table}.{source.json_column}"
                    for source in alias.reference_sources
                ),
            }
            for source in alias.reference_sources:
                observations = [
                    observation
                    for (
                        table,
                        json_column,
                        path,
                        prefix,
                    ), observation in references.items()
                    if (table, json_column, path)
                    == (source.source_table, source.json_column, source.array_path)
                    and (source.value_prefix is None or source.value_prefix == prefix)
                ]
                # JSON reference IDs are strings. Do not equate INTEGER 1 with
                # TEXT '1', strip prefixes, case-fold IDs or parse semantic names.
                shared.update(
                    value
                    for observation in observations
                    for value in observation["sample_ids"]
                    if ("str", value) in samples
                )
            if not shared:
                continue
            candidates.append(
                {
                    "alias_object_type": alias.object_type,
                    "identity_alias_of": owner.object_type,
                    "owner_source_table": owner.source_table,
                    "owner_primary_key": [column],
                    "owner_object_id_expression": owner.object_id_expression,
                    "owner_namespace_id": owner.namespace_id,
                    "reference_sources": [
                        source.model_dump(mode="json", exclude={"evidence_references"})
                        for source in alias.reference_sources[:8]
                    ],
                    "omitted_reference_source_count": max(
                        0, len(alias.reference_sources) - 8
                    ),
                    "exact_matching_sample_ids": sorted(shared)[:2],
                    "evidence_references": sorted(evidence),
                    "full_source_membership_verified": False,
                    "semantic_correctness": "unverified",
                }
            )
    return {
        "candidates": candidates[:maximum_candidates],
        "omitted_candidate_count": max(0, len(candidates) - maximum_candidates),
        "automatic_mapping_changes": False,
        "instructions": (
            "Exact bounded raw-ID overlap only proposes an identity_alias_of for an "
            "existing JSON-reference mapping and existing non-alias scalar-PK owner. "
            "Names and prefixes alone do not establish identity. Author the choice "
            "with identity_alias_interpretation, evidence and explicit uncertainty, "
            "or abstain. Full-source membership of every member of every declared "
            "reference source remains pending after proposal and mandatory before "
            "export. Do not create owner objects to satisfy an alias or discard "
            "unknown members. Accepted endpoints use the owner's canonical type "
            "and namespace; retain unlinked owner rows. Candidates are not proofs."
        ),
    }
