"""Set reconciliation for exactly equal qualified relation facts."""

from bisect import bisect_right


def o2o_occurrence_locator(execution_results):
    return _occurrence_locator(execution_results, "object_object_relations")


def e2o_occurrence_locator(execution_results):
    return _occurrence_locator(execution_results, "event_object_relations")


def _occurrence_locator(execution_results, table_name):
    starts, segments = [], []
    position = 0
    for result in execution_results:
        if not result.success or result.intermediate_table_name != table_name:
            continue
        rows = result.materialized_rows or result.preview_rows
        if not rows:
            continue
        starts.append(position)
        segments.append(result)
        position += len(rows)

    def locate(index):
        segment = bisect_right(starts, index) - 1
        result = segments[segment]
        reference = {
            "statement_index": result.statement_index,
            "row_index": index - starts[segment],
        }
        if result.materialized_rows_reference and result.materialized_rows:
            reference["materialization_path"] = result.materialized_rows_reference.path
        else:
            reference["artifact"] = "sql_execution_results.json"
            reference["row_collection"] = (
                "materialized_rows" if result.materialized_rows else "preview_rows"
            )
        return reference

    return locate


def reconcile_e2o_rows(rows, occurrence_locator=None):
    """Normalize exact qualified E2O facts without losing raw occurrences.

    Optional event/object type claims must not contradict one another. Such
    groups and malformed identities remain unchanged for normal validation.
    Different qualifiers remain separate facts, even for the same endpoints.
    Extra source/provenance values do not define an OCEL relation's identity;
    every repeated occurrence retains its complete raw row in the audit.
    """
    groups = {}
    invalid_groups = set()
    invalid_row_count = 0
    for index, row in enumerate(rows):
        key = (row.get("event_id"), row.get("object_id"), row.get("qualifier"))
        if not all(isinstance(value, str) for value in key) or not key[0] or not key[1]:
            invalid_row_count += 1
            continue
        group = groups.setdefault(key, {"indices": [], "type_claims": {}})
        group["indices"].append(index)
        for field in ("event_type", "object_type"):
            if field not in row:
                continue
            value = row[field]
            if not isinstance(value, str) or not value:
                invalid_groups.add(key)
                continue
            group["type_claims"].setdefault(field, set()).add(value)
    conflicting = {
        key
        for key, group in groups.items()
        if any(len(values) > 1 for values in group["type_claims"].values())
    }
    blocked = invalid_groups | conflicting
    output, first, duplicate_groups = [], {}, {}
    completed_type_claim_count = 0

    def occurrence(index):
        return {
            **(
                occurrence_locator(index)
                if occurrence_locator
                else {"input_row_index": index}
            ),
            "source_row": dict(rows[index]),
        }

    for index, row in enumerate(rows):
        key = (row.get("event_id"), row.get("object_id"), row.get("qualifier"))
        if (
            not all(isinstance(value, str) for value in key)
            or not key[0]
            or not key[1]
            or key in blocked
        ):
            output.append(row)
            continue
        previous = first.get(key)
        if previous is None:
            first[key] = index
            # A later representation can supply one consistent observed type
            # claim absent from the first. Copy, never mutate the saved row;
            # this completion neither infers a type nor changes fact identity.
            completions = {
                field: next(iter(values))
                for field, values in groups[key]["type_claims"].items()
                if field not in row
            }
            completed_type_claim_count += bool(completions)
            output.append({**row, **completions} if completions else row)
            continue
        if key not in duplicate_groups:
            duplicate_groups[key] = {
                "event_id": key[0],
                "object_id": key[1],
                "qualifier": key[2],
                "occurrences": [occurrence(previous)],
            }
        duplicate_groups[key]["occurrences"].append(occurrence(index))
    return output, {
        "identity_basis": "event ID, object ID and exact qualifier",
        "raw_row_count": len(rows),
        "distinct_fact_count": len(output),
        "duplicate_source_row_count": len(rows) - len(output),
        "duplicate_fact_count": len(duplicate_groups),
        "duplicate_lineage": list(duplicate_groups.values()),
        "type_claim_completion_fact_count": completed_type_claim_count,
        "invalid_identity_row_count": invalid_row_count,
        "invalid_type_claim_fact_count": len(invalid_groups),
        "conflicting_fact_count": len(conflicting),
        "conflicting_facts": [
            {
                "event_id": key[0],
                "object_id": key[1],
                "qualifier": key[2],
                "type_claims": {
                    field: sorted(values)
                    for field, values in groups[key]["type_claims"].items()
                },
                "occurrences": [occurrence(i) for i in groups[key]["indices"]],
            }
            for key in sorted(conflicting)
        ],
        "raw_sql_rows_unchanged": True,
        "interpretation": (
            "One qualified event-object fact can have multiple source "
            "representations; this does not merge events, objects or roles."
        ),
    }


def reconcile_o2o_rows(rows, occurrence_locator=None):
    """Retain the first exact fact and every duplicate occurrence's provenance.

    Direction and literal qualifier are part of identity. Invalid row shapes are
    never repaired by this operation and remain available to normal validation.
    Raw SQL results are not mutated. This is edge-set normalization, not event
    deduplication, relationship inference or temporal-history reconstruction.
    """
    output, first, duplicate_groups = [], {}, {}

    def occurrence(index):
        return {
            **(
                occurrence_locator(index)
                if occurrence_locator
                else {"input_row_index": index}
            ),
            "source_row": dict(rows[index]),
        }

    for index, row in enumerate(rows):
        key = (row.get("object_id_1"), row.get("object_id_2"), row.get("qualifier"))
        if not all(isinstance(value, str) for value in key):
            output.append(row)
            continue
        previous = first.get(key)
        if previous is None:
            first[key] = index
            output.append(row)
            continue
        if key not in duplicate_groups:
            duplicate_groups[key] = {
                "object_id_1": key[0],
                "object_id_2": key[1],
                "qualifier": key[2],
                "occurrences": [occurrence(previous)],
            }
        duplicate_groups[key]["occurrences"].append(occurrence(index))
    return output, {
        "identity_basis": "ordered endpoints and exact qualifier",
        "raw_row_count": len(rows),
        "distinct_fact_count": len(output),
        "duplicate_source_row_count": len(rows) - len(output),
        "duplicate_fact_count": len(duplicate_groups),
        "duplicate_lineage": list(duplicate_groups.values()),
        "raw_sql_rows_unchanged": True,
        "interpretation": (
            "One directed qualified relation fact can have multiple source "
            "representations; this does not imply one event or a change history."
        ),
    }
