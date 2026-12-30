# Validation and repair

OCEL Agent Lab checks the extraction as it runs. In the [workflow](workflow.md), **Agent 5** denotes the validators and repair coordinator, together with the optional model roles that propose corrections. For a fixed artifact, source snapshot and configuration, the validators return the same findings regardless of which model proposed the mapping. Reference logs enter the [evaluation](evaluation.md) only after extraction.

## What the workflow checks

| Stage | Checks |
| --- | --- |
| Process candidates | Do the proposed tables exist? Which potential events in the source does the selected process cover? |
| Extraction blueprint | Do the mappings use known columns and valid join paths? Do they define event identities, timestamps and links to objects within the selected scope? |
| SQL preview (optional) | Do the queries compile and stay within the configured limits? Bounded diagnostics check for problems such as joins that multiply rows unexpectedly. |
| Full query results | Are event and object identifiers unique, event timestamps valid and relationship endpoints present? Do joins produce duplicate links or unexplained increases in row counts? |
| OCEL construction and export | Does every event have an object link? Do simultaneous changes to the same object attribute agree? The exporter checks foreign keys before committing the SQLite file. |

In the illustrative schema in Figure 6.2 of the thesis, order 10 contains three items. Joining the order to its items in the event query would produce three *Create Order* rows with the same identifier, `ev_10`. The [validator](../backend/app/validation/materialized_data.py) reports `duplicate_materialized_event_id`. The intended mapping reads the event once from the order and uses the join in the event-to-object query. This gives one event with four links, one to the order and one to each item.

## How automatic repair works

The [default configuration](../configs/default.yaml) enables deterministic blueprint repair. Candidate repair, SQL preview and repair after full execution have separate switches. When enabled, candidate repair uses a targeted LLM proposal for eligible coverage issues. In hybrid mode, blueprint repair tries deterministic corrections first and can request an LLM patch for unresolved issues. With blueprint repair enabled, the default preview budget allows one recompilation. After full execution, supported repairs change the blueprint deterministically and rerun the queries.

The [repair coordinator](../backend/app/validation/repair_coordinator.py) tests a proposed change on a copy. For blueprint and post-SQL repairs, the proposal must resolve the targeted findings or make measurable progress on coverage. The coordinator rejects a patch that introduces a blocking issue, increases the number of schema or unexplained join findings, or raises the weighted severity of the remaining issues. The coordinator limits attempts and retains a validated fallback when available.

To inspect the first blueprint repair, compare `validation_before.json` and `validation_after.json` under `repair/agent3_blueprint/attempt_01/` in the [run directory](outputs.md). In `attempt_metadata.json`, the fields `patch_applied`, `trigger_issue_resolved` and `stage_completed` record distinct outcomes. In the [quick-start example](../README.md#quick-start), the first repair adds missing source keys to the event mappings. For *Payment Received*, the key is `payments.payment_id`. The attempt records the correction, while `metadata.json` gives the outcome of the whole run.

## When a run stops

A background job marked `finished` can still leave the workflow waiting for input. Check the run status before starting another job.

- **`waiting_for_process_selection`**. Choose a candidate in the interface. This resumes the same run.
- **`waiting_for_review` or `failed`**. Read the failure reason and available validation report. With a saved blueprint or a suitable planning draft, choose **Diagnose and propose repair (LLM call)**. You can supply domain information. Inspect the proposal before choosing **Apply reviewed correction and continue**. Alternatively, **Diagnose, repair and continue automatically** authorizes both steps together. The [review prompt](../prompts/review_proposal.md) is used for this diagnosis.
- **Interrupted job**. If the run still shows `running` after a backend restart, choose **Check for an interrupted job**. Use **Continue from saved checkpoint** when available.

[Recovery](../backend/app/workflow/recovery.py) requires approval for a new attempt and possible model costs. It verifies the source hash and creates a linked run with the remaining blueprint and post-SQL repair budgets. A run can be followed by at most two successive recoveries. Start a new run if the source changed or no accepted selection exists.

A technically valid export can still misrepresent the process, for instance by treating a correction as a new business event. The thesis reports diagnostic partial exports from saved work separately and excludes them from successful completions.

[Back to the project overview](../README.md)
