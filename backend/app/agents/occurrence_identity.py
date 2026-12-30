"""Source-grounded representation hypotheses, never automatic event merging."""

from collections import defaultdict


def occurrence_identity_work(schema, selection, proposal=None):
    groups = defaultdict(list)
    for disposition in selection.selected_candidate.timestamp_dispositions:
        if disposition.disposition != "mapped_to_event" or not disposition.event_type:
            continue
        evidence = disposition.evidence_id.split(":")
        if len(evidence) != 3 or evidence[0] != "timestamp":
            continue
        _, table_name, column_name = evidence
        if table_name not in selection.selected_candidate.relevant_tables:
            continue
        table = schema.get_table(table_name)
        if table.row_count == 0 or column_name not in {
            column.name for column in table.columns
        }:
            continue
        groups[disposition.event_type].append(
            {
                "source_table": table_name,
                "timestamp_column": column_name,
                "evidence_id": disposition.evidence_id,
                "source_key_columns": table.primary_key,
            }
        )
    hypotheses = [
        {"activity_hint": name, "representations": sources}
        for name, sources in sorted(groups.items())
        if len({source["source_table"] for source in sources}) > 1
    ]
    from app.agents.occurrence_associations import occurrence_association_recipes

    return {
        "hypotheses": hypotheses,
        "association_recipes": occurrence_association_recipes(
            schema, selection, proposal
        ),
        "instructions": (
            "Several sources share an activity hint. Investigate whether they "
            "represent one occurrence before creating independent events. A matching "
            "name or timestamp alone is insufficient. Compare the complete observed "
            "occurrence tuple and stable context keys using supplied profiles "
            "or typed evidence. Map identical named identity attributes on "
            "each representation and add an explicit event_identity_rule. Preserve all "
            "additional object links and unmatched occurrences. For a source with "
            "multiple association rows, declare association_object_types "
            "only with evidence; the reconciler requires distinct associations and an "
            "identical fixed context, time and consistent attributes. Do not discard "
            "an association source because it repeats another source's measurement. "
            "Different activity hints or an undecoded secondary clock do not remove "
            "source associations. A verified complete raw-tuple E2O join can attach "
            "them to the mapped canonical event without exporting another event or "
            "asserting another time unit. Sample-based recipes require verification. "
            "Unproven equivalence remains an explicit uncertainty, not deduplication."
        ),
    }
