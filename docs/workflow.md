# From a SQLite database to an event log

A payment record might contain the ID of an invoice but no order number. To follow the history of the order, an analyst needs to know which invoice the payment settled and which order that invoice belongs to. OCEL Agent Lab records this interpretation in an **extraction blueprint** before it generates SQL.

The [workflow controller](../backend/app/workflow/runner.py) coordinates the stages described in Chapters 5 and 6 of the thesis. The dashboard submits a background job through FastAPI. The experiment scripts call the same Python controller directly. Both use the [same artifact definitions](../backend/app/domain/models.py).

## Choosing the process

The [dataset manager](../backend/app/datasets/manager.py) opens a registered SQLite database read-only. The initial context describes the tables, columns and keys, together with sample rows and any supplied [source documentation](datasets.md). The same schema often supports several process views. For instance, an analyst investigating late payments needs a different scope from one studying shipment delays.

**Agent 1** [proposes candidate processes](../backend/app/agents/candidate_process.py). Each candidate names the relevant tables and suggests object types and activities. Candidates can also record supporting timestamp columns and uncertainties about the proposed events. With evidence collection enabled, the controller checks requests for further observations, runs permitted queries within the configured limits and returns the findings to the model.

**Agent 2** [selects one candidate](../backend/app/agents/process_selection.py). In manual mode, the workflow saves the candidates and waits for a choice. The controller checks the chosen identifier against that run’s candidates before continuing. In automatic mode, the highest confidence wins, with the first candidate winning an exact tie. If the proposed scope has insufficient support in the data, the workflow can still pause for review.

The [benchmark selection rule](../experiments/run_readiness_attempt.py) uses the manual checkpoint to select the candidate covering the most distinct relevant tables. Confidence breaks ties, followed by candidate order. This reflects the database-wide task in the [evaluation](evaluation.md).

## Mapping records to events and objects

**Agent 3** [constructs the blueprint](../backend/app/agents/blueprint.py) for the chosen process. In the [quick start](../README.md#quick-start), the built-in blueprint for *Order-to-Cash* maps a payment as follows.

| Decision | Mapping for *Payment Received* |
| --- | --- |
| Which row represents the event? | A row in `payments`, identified by `payment_id`. |
| When did it happen? | The value of `payments.paid_at`. |
| Which invoice was settled? | The invoice referenced by `payments.invoice_id`. |
| Which order and customer were involved? | Follow the invoice to its order, then the order to its customer. |

In LLM mode, Agent 3 proposes a complete blueprint directly or, with adaptive evidence enabled, [revises a draft](../backend/app/evidence/agent3_loop.py) as additional observations become available. The controller applies each accepted change while preserving unaffected mappings. Adaptive planning requires explicit finalization and resolution of blocking evidence requests before the blueprint proceeds to validation.

For the initial candidates and direct blueprint generation, an invalid structured response triggers one correction request. If the corrected output is still invalid, the direct path uses a deterministic fallback and sets `fallback_used` in the trace. If the evidence loop returns no executable blueprint, the workflow pauses at `waiting_for_review` before generating SQL.

## Executing the mapping

**Agent 4** [compiles the validated blueprint](../backend/app/agents/sql_generation.py) into six read-only SQL statements. The event query emits one event per mapped occurrence. Separate queries extract objects, event-to-object links (E2O), object-to-object links (O2O) and the attributes of events and objects. This separation lets one payment have several links without repeating the event.

**Agent 5** covers [validation and repair](validation-and-repair.md) at several stages. It checks the proposed scope and blueprint before compilation and the complete results after execution. Once the results pass validation, the builder applies any declared event identity rules and the exporter writes the [OCEL and inspection files](outputs.md).

## Prompt templates

The stage numbers describe responsibilities in the workflow. Agents 1 and 3 perform the main model-assisted tasks. The quick start uses built-in examples for both.

| Operation | Template |
| --- | --- |
| Identify candidate processes | [Candidate processes](../prompts/agent_1_candidate_processes.md) |
| Correct a selected candidate | [Candidate repair](../prompts/agent_1_candidate_repair.md) |
| Propose or revise mappings | [Extraction blueprint](../prompts/agent_3_blueprint.md) |
| Propose a targeted blueprint correction in hybrid mode | [Validation and repair](../prompts/agent_5_validation_repair.md) |
| Diagnose saved work during recovery | [Review proposal](../prompts/review_proposal.md) |

The shared agent class loads the [Agent 2 file](../prompts/agent_2_process_selection.md) when it initializes the component. Selection itself runs in Python and ignores the prompt text. Agent 4 has no prompt. For model calls, the [prompt builder](../backend/app/agents/base.py) combines the template with the task context and expected response schema.

[Back to the project overview](../README.md)
