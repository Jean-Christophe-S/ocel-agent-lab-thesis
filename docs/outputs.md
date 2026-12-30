# Inspecting an extraction

Open a run in **Workflow Runs** to inspect its saved results, or select **Download run artifacts** to obtain a ZIP archive. The paths below are relative to `outputs/runs/<run_id>/`. A paused or failed run contains the files written up to the point where it stopped.

Start with `metadata.json` for the run status and `workflow_state.json` for the saved workflow state. For a completed extraction, **`ocel/ocel2.sqlite`** is the OCEL 2.0 file to open in a process mining tool.

## Follow a payment

In the [quick start](../README.md#quick-start), payment 4000 settles invoice 3000 for order 100. Open `ocel/ocel2.sqlite` in a SQLite viewer and run the following query.

```sql
SELECT e.ocel_type AS activity,
       o.ocel_type AS object_type,
       o.ocel_id AS object_id,
       eo.ocel_qualifier AS role
FROM event AS e
JOIN event_object AS eo ON eo.ocel_event_id = e.ocel_id
JOIN object AS o ON o.ocel_id = eo.ocel_object_id
WHERE e.ocel_id = 'payment-received-4000'
ORDER BY o.ocel_type;
```

| Activity | Object type | Object ID | Role |
| --- | --- | --- | --- |
| Payment Received | Customer | 1 | paid by |
| Payment Received | Invoice | 3000 | settles |
| Payment Received | Order | 100 | paid for |
| Payment Received | Payment | 4000 | records |

All four rows refer to one event. The role on each link explains how the object participated. To see the source record behind the event, open **`materialized_rows.sqlite`** in the run directory and query the intermediate event rows.

```sql
SELECT json_extract(row_json, '$.source_table') AS source_table,
       json_extract(row_json, '$.source_pk') AS source_key,
       json_extract(row_json, '$.timestamp') AS event_time
FROM materialized_rows
WHERE statement_index = 0
  AND json_extract(row_json, '$.event_id') = 'payment-received-4000';
```

The result identifies row `4000` in `payments` and gives the event time as `2026-02-10T10:00:00Z`. The corresponding rule in `final_extraction_blueprint.json` takes this time from `payments.paid_at`.

## Trace a decision through the run

| Question | Files to inspect |
| --- | --- |
| What did the workflow know about the source? | `schema_context.json` and `schema_evidence_catalog.json` |
| Why was this process chosen? | `process_candidates.json` and `process_selection.json` |
| Did the mapping change? | `extraction_blueprint.json` holds the current mapping. With blueprint repair enabled, compare `original_extraction_blueprint.json` with `final_extraction_blueprint.json` and check `repair_history.json` and `repair/`. |
| Which SQL produced these rows? | `sql_generation_result.json` contains the queries. `sql_execution_results.json` records column names, row counts, previews and references to the full results. |
| What did the checks establish? | `validation_report.json` and `ocel_quality_report.json` describe the findings and coverage. `semantic_uncertainties.json` records unresolved interpretations. |
| Which settings and model calls were involved? | `config.yaml`, `metadata.json`, `prompts/` and `traces/`. Check the execution mode and output source in the traces to distinguish model calls from built-in generators. |

In `materialized_rows.sqlite`, the full query results share one table, `materialized_rows`. Its `statement_index` identifies the logical relation. Indices 0 through 5 correspond to events, objects, E2O links, O2O links, event attributes and object attributes, respectively. The [builder](../backend/app/ocel/builder.py) assembles the log after validation and any declared event reconciliation.

## Reading the exported log

The [SQLite exporter](../backend/app/ocel/exporters.py) stores initial object values and timestamped changes in the log. It writes values known only from a snapshot to `ocel/snapshot_attributes.json`. Keep this file alongside the log if the analysis needs those values. The files `ocel/ocel.json`, `ocel/ocel_internal.json` and `ocel/csv/` provide views for inspection.

The following counts illustrate why the [evaluation](evaluation.md) compares stored and imported facts separately.

| Quick-start log | Events | Objects | E2O links | O2O links |
| --- | ---: | ---: | ---: | ---: |
| Stored SQLite file | 21 | 27 | 62 | 52 |
| After import with PM4Py 2.7.22 | 21 | 23 | 62 | 40 |

The four products are connected to order items through object-to-object relationships. No event refers to them directly. In this example the importer omits those products and their 12 object-to-object links. To identify the affected objects in `ocel/ocel2.sqlite`, run the following query.

```sql
SELECT o.ocel_type, o.ocel_id
FROM object AS o
WHERE NOT EXISTS (
    SELECT 1 FROM event_object AS eo
    WHERE eo.ocel_object_id = o.ocel_id
)
ORDER BY o.ocel_type, o.ocel_id;
```

Before sharing a run archive, review the stored data. The intermediate tables contain extracted values, and prompts and traces can include sample records or supplied documents.

[Back to the project overview](../README.md)
