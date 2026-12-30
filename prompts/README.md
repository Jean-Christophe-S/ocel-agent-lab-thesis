# Prompt templates

The model receives a template together with the structured context for the current task. The [workflow guide](../docs/workflow.md) explains how the controller selects that context.

## Process identification and mapping

| Template | Use |
| --- | --- |
| [Agent 1 · Process candidates](agent_1_candidate_processes.md) | Propose and rank processes supported by the database. |
| [Agent 3 · Extraction blueprint](agent_3_blueprint.md) | Map source records to events, objects and their relationships. |

[Agent 2](../backend/app/agents/process_selection.py) applies a selection rule or accepts a human choice. The common agent loader reads the [selection template](agent_2_process_selection.md) and records its path in the trace. Its contents do not influence selection. [Agent 4](../backend/app/agents/sql_generation.py) compiles the blueprint directly into SQL. Neither stage invokes a model.

## Validation and repair

Agent 5 coordinates deterministic checks and bounded repair. Two templates support the optional model-assisted steps.

| Template | Use |
| --- | --- |
| [Process candidate repair](agent_1_candidate_repair.md) | Propose additions to address a specific gap in candidate coverage. |
| [Blueprint repair](agent_5_validation_repair.md) | Propose a patch in response to validation findings. |

The [review template](review_proposal.md) applies when diagnosing a stopped run from saved work. See [recovery](../docs/validation-and-repair.md#when-a-run-stops) for the review and continuation options.

## Direct extraction baseline

The [Codex baseline prompt](../experiments/protocols/codex_benchmark_prompt_v2.txt) defines the database-wide extraction task used in the comparison. It is separate from the application's templates.
